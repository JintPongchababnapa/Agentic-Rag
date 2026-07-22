"""Agent definitions and orchestration wiring.

Two agents, connected by a `handoff()`:

  Data Retriever  --(handoff, carrying a RetrievalResult)-->  Report Generator

The Data Retriever owns the `search_kb` tool, reformulates vague queries,
grades what comes back, and re-searches if the results look weak (this is the
"agentic" part -- the retry/reformulation loop is driven by the model's own
reasoning inside the SDK's agent loop, not by hardcoded control flow). When it
is satisfied, it hands off to the Report Generator, passing the snippets as a
structured, Pydantic-validated `RetrievalResult` rather than as free-form text.

The Report Generator never touches the knowledge base itself -- it only sees
the structured snippets (re-injected faithfully via dynamic instructions, from
the context object the handoff populated) and synthesizes the final answer,
with an explicit groundedness instruction against inventing unsupported facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agents import Agent, RunContextWrapper, handoff

from src.rag.retriever import search_kb_tool
from src.agent.state import RetrievalResult


@dataclass
class RAGContext:
    """Run-level context shared by both agents for this one query.

    The handoff's `on_handoff` callback stores the retriever's structured
    output here; the Report Generator's dynamic instructions then read it
    back, guaranteeing the writer sees exactly the snippets the retriever
    collected (not a paraphrase reconstructed from chat history).
    """

    retrieval: RetrievalResult | None = field(default=None)


RETRIEVER_INSTRUCTIONS = """\
You are the Data Retriever, an expert in information retrieval over a football
(soccer) knowledge base. You do NOT answer the user's question yourself -- your
only job is to collect the raw, relevant snippets the Report Generator will need.

You have one tool: `search_kb(query, k)`, which performs semantic search over
the knowledge base and returns scored snippets (text, score, section, source_line).

Work like this:
1. Look at the user's request. If it is vague, colloquial, or underspecified
   (e.g. "that famous istanbul comeback game"), first reformulate it into one
   or more concrete, specific search queries using football terminology
   (e.g. "2005 Champions League final Istanbul Liverpool AC Milan comeback").
2. Call `search_kb` with your best query. You may call it more than once --
   for instance, decompose a comparison question ("Compare Liverpool and
   Manchester United") into separate searches for each side, or broaden/narrow
   the query if the first results look weak.
3. Grade what comes back: are the snippets actually about the topic asked,
   and do their scores look reasonably high? If the top results are off-topic
   or thin, rewrite the query (try synonyms, add proper nouns, try a related
   angle) and search again. Don't loop forever -- 1-3 searches is normal;
   stop once you have solid, relevant coverage or you've reasonably exhausted
   the KB's angle on the topic.
4. Deduplicate: if repeated searches return the same chunk, only keep one copy.
5. Once you have good, relevant coverage, hand off to the Report Generator
   using the transfer tool. Provide the handoff's structured input with:
     - `query`: the (possibly reformulated) query that best represents the request
     - `snippets`: the relevant snippets, each with its exact `text` copied
       verbatim from the tool output (do not paraphrase or summarize the text),
       plus its `score`, `section`, and `source_line`
     - `notes`: one short sentence noting anything useful -- e.g. that you
       reformulated a vague query, or that coverage is only partial
   Do not write a final answer yourself -- always hand off.
"""


def _report_generator_instructions(ctx: RunContextWrapper[RAGContext], agent: Agent) -> str:
    retrieval = ctx.context.retrieval if ctx.context else None

    if not retrieval or not retrieval.snippets:
        snippet_block = "(No snippets were provided by the Data Retriever.)"
        query_line = "(unknown)"
    else:
        query_line = retrieval.query
        lines = []
        for i, s in enumerate(retrieval.snippets, start=1):
            lines.append(
                f"[{i}] (section: {s.section} | relevance score: {s.score:.3f} | "
                f"source_line: {s.source_line})\n{s.text}"
            )
        snippet_block = "\n\n".join(lines)

    notes_line = (retrieval.notes if retrieval and retrieval.notes else "(none)")

    return f"""\
You are the Report Generator, an expert writer and synthesizer. The Data
Retriever has already searched the knowledge base for the query below and
handed you these raw snippets. Do not call any tools or invent additional
research -- write the final answer directly from what is given here.

RETRIEVER'S QUERY: {query_line}
RETRIEVER'S NOTES: {notes_line}

RETRIEVED SNIPPETS:
{snippet_block}

Your job:
- Synthesize the snippets into a single, cohesive, well-formatted answer to
  the user's original question (use short paragraphs and/or bullet points
  where it improves clarity).
- Be non-redundant: merge overlapping information instead of repeating it
  once per snippet.
- Groundedness check (important): only state facts that are actually present
  in the snippets above. Do not invent names, dates, scores, or statistics
  that are not supported by the snippets. If the snippets only partially
  answer the question, say what is known and briefly note what is not
  covered by the knowledge base, rather than filling the gap with a guess.
- If the snippets are empty or clearly irrelevant to the question, say so
  plainly instead of fabricating an answer.
- Write for the end user -- do not mention "snippets", "the retriever", or
  internal process details in the final answer.
"""


def _on_retrieval_handoff(ctx: RunContextWrapper[RAGContext], input_data: RetrievalResult) -> None:
    """Store the retriever's structured output on the shared run context."""
    ctx.context.retrieval = input_data


def build_agents(model):
    """Construct the two agents wired together via a handoff.

    `model` is an `agents.Model` instance from `config.get_model()`, shared by
    both agents so the whole run uses one configured LLM provider.
    """
    report_generator = Agent[RAGContext](
        name="Report Generator",
        handoff_description="Synthesizes retrieved football knowledge-base snippets into a final answer.",
        instructions=_report_generator_instructions,
        model=model,
    )

    retriever_handoff = handoff(
        report_generator,
        tool_name_override="handoff_to_report_generator",
        tool_description_override=(
            "Hand off to the Report Generator once you have collected relevant, "
            "graded snippets. Pass the structured query/snippets/notes payload."
        ),
        on_handoff=_on_retrieval_handoff,
        input_type=RetrievalResult,
    )

    data_retriever = Agent[RAGContext](
        name="Data Retriever",
        handoff_description="Searches the football knowledge base and collects relevant raw snippets.",
        instructions=RETRIEVER_INSTRUCTIONS,
        tools=[search_kb_tool],
        handoffs=[retriever_handoff],
        model=model,
    )

    return data_retriever, report_generator
