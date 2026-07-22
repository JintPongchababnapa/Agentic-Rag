# Agentic RAG — Football Knowledge Base

A two-agent **Agentic RAG** system built on the **OpenAI Agents SDK**. A user
asks a football question; a **Data Retriever** agent searches a local knowledge
base and hands structured snippets to a **Report Generator** agent, which writes
the final, grounded answer.

The assignment asked for basic RAG. This goes a **step beyond** into *agentic*
RAG — the retrieval step reasons about its own results instead of doing a single
blind lookup. `PLAN.md` holds the full design record; this README covers the
rationale, architecture, structure, and how to run it.

---

## Why Agentic RAG (not plain RAG)?

**Basic RAG** is a straight line: embed the user's query → fetch top-k chunks →
stuff them into the prompt → generate. It trusts the first search and never
looks back. That breaks on vague queries ("that famous istanbul comeback
game"), on multi-part questions ("compare X and Y"), and whenever the first
lookup is thin or off-topic.

**Agentic RAG** puts an LLM *in control of retrieval*. The Data Retriever
decides how to search, judges what came back, and searches again if needed —
before any answer is written.

| | Basic RAG | **Agentic RAG (this project)** |
|---|---|---|
| Retrieval | one-shot top-k, fixed query | agent **reformulates** the query and searches **multiple rounds** |
| Vague / colloquial input | embedded verbatim | **rewritten** into concrete football terms first |
| Multi-part questions | single lookup | **decomposed** into separate searches, then merged |
| Relevance | trust whatever returns | agent **grades** snippets, re-searches if weak |
| Answer trust | generate blindly | explicit **groundedness** rule — no facts absent from snippets |
| Control flow | hardcoded straight line | **agent loop** driven by the SDK runtime (LLM decides) |

The "agency" is not hand-written Python control flow — there is no `if vague:`
branch and no retry counter. It emerges from the Retriever's **instructions**
plus the SDK's built-in **agent loop**: an agent with a tool decides *when* and
*how often* to call it, and when its snippets are good enough to hand off.

---

## Architecture

```mermaid
flowchart TD
    U([User query]) --> M["Entry point<br/>src/main.py CLI · src/app.py UI<br/>Runner.run_sync"]
    M --> DR

    subgraph DR["Data Retriever · agent"]
        direction TB
        R1["1 · Reformulate query if vague"]
        R2["2 · search_kb tool<br/>semantic cosine search"]
        R3["3 · Grade snippet relevance"]
        R1 --> R2 --> R3
        R3 -->|weak / thin / off-topic| R1
    end

    KB[("data/raw/knowledge_base.txt<br/>MiniLM embeddings, in-memory")] -.-> R2

    DR -->|"handoff — RetrievalResult<br/>(Pydantic: query, snippets, notes)"| RG

    subgraph RG["Report Generator · agent"]
        direction TB
        G1["Synthesize · dedupe · format"]
        G2["Groundedness check"]
        G1 --> G2
    end

    RG --> A([Final answer to user])
```

The retrieve → grade → re-search loop, and the handoff, over time:

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant DR as Data Retriever
    participant KB as search_kb (tool)
    participant RG as Report Generator

    U->>DR: raw query
    loop 1–3 rounds, until coverage is good
        DR->>DR: reformulate / decompose query
        DR->>KB: search_kb(query, k)
        KB-->>DR: scored snippets
        DR->>DR: grade relevance
    end
    DR->>RG: handoff(RetrievalResult)
    Note over DR,RG: snippets travel as validated data,<br/>not paraphrased prose
    RG->>RG: synthesize + groundedness check
    RG-->>U: final grounded answer
```

**Coordination pattern = `handoff` (the SDK's named pattern).** The Retriever
owns `search_kb` as a **function tool**; when satisfied it calls
`handoff_to_report_generator`, transferring control to the writer.

Two details make the handoff robust:

- **`input_type=RetrievalResult`** forces the Retriever to emit a
  schema-validated payload (query + snippets + notes) instead of free-form
  prose. Snippets travel as **data**, not a lossy paraphrase.
- An **`on_handoff` callback** stores that payload on a shared `RAGContext`.
  The Report Generator's **dynamic instructions** re-read it and re-inject the
  snippets verbatim into its own system prompt — so the writer's view of "what
  was retrieved" always matches the structured data exactly, not a
  reconstruction from chat history.

The Report Generator never touches the knowledge base — clean separation: one
agent retrieves, one agent writes.

---

## Project structure

```
Agentic-RAG/
├── data/
│   └── raw/
│       └── knowledge_base.txt   # curated football facts: player profiles, club
│                                #   history, match reports, commentary
├── src/                         # a Python package — run with `python -m src.…`
│   ├── main.py                  # CLI entry point            (python -m src.main)
│   ├── app.py                   # Gradio web UI              (python -m src.app)
│   ├── agent/                   # singular — avoids shadowing the openai-agents
│   │   │                        #   SDK, which imports as `agents`
│   │   ├── nodes.py             # Data Retriever + Report Generator + handoff wiring
│   │   └── state.py             # Pydantic contracts: Snippet, RetrievalResult, RAGContext
│   ├── rag/
│   │   └── retriever.py         # chunk + embed + cosine search_kb (no API key needed)
│   └── utils/
│       └── config.py            # .env loading + provider factory (Gemini/Azure/OpenAI)
├── .env.example                 # config template (no secrets)
├── requirements.txt
├── Dockerfile                   # portable image (CPU-only, model baked in)
├── docker-compose.yml           # `rag` (CLI) and `ui` (web) services
├── PLAN.md                      # full design rationale
└── README.md
```

> **The code is a package.** Always run from the **repo root** using module form
> (`python -m src.main`), never `python src/main.py` from inside `src/`. Package
> imports (`from src.agent.nodes import …`) only resolve with the repo root on
> the path.

---

## Setup

Requires Python 3.11+.

```powershell
# From the repo root
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(bash / Git Bash: `python -m venv .venv && source .venv/Scripts/activate && pip install -r requirements.txt`.)

## Configure `.env`

```powershell
Copy-Item .env.example .env
```

`src/utils/config.py` is a provider factory that branches on `LLM_PROVIDER` —
swapping providers needs **no code changes**. Three are supported:

- **`gemini`** (the provider this project was verified on). Google Gemini via its
  OpenAI-compatible endpoint. Get a key from
  <https://aistudio.google.com/apikey>, set `GEMINI_API_KEY`, and pick a current
  model with `GEMINI_MODEL` (default `gemini-3.5-flash`). The free tier has zero
  request quota on some projects; billing may need enabling on the Google Cloud
  project for the key to work.
- **`azure`** — the assignment's `gpt-5-mini` Azure OpenAI deployment. Fill in
  `AZURE_OPENAI_API_KEY` (endpoint/deployment/api-version are pre-filled). The
  assignment's key is gated behind an email request.
- **`openai`** — plain OpenAI or any OpenAI-compatible endpoint. Set
  `OPENAI_API_KEY` (and optionally `OPENAI_MODEL` / `OPENAI_BASE_URL`).

**Never commit a real `.env`** — it's already in `.gitignore`.

## Run

> **First run only:** run `python -m src.rag.retriever` once (see below) to
> download and cache the embedding model. `main.py` runs the HF hub in offline
> mode for clean output, so it expects the model to already be cached.

Run as a module from the repo root:

```powershell
# One query
python -m src.main "What is Lionel Messi's playing style?"

# All 4 sample queries in sequence
python -m src.main

# Just print the sample queries
python -m src.main --list-samples
```

If `.env` isn't configured, `main.py` fails fast with a clear
`[Configuration error]` naming the missing variable — no raw traceback.

## Web UI

A minimal Gradio UI (`src/app.py`): one text box, type a question, get the
synthesized answer as Markdown. Reuses the exact same pipeline as the CLI.

```powershell
# Native
python -m src.app
# then open http://localhost:7860
```

```bash
# Docker
docker compose up ui        # open http://localhost:7860
# or:
docker run --rm --env-file .env -p 7860:7860 --entrypoint python agentic-rag -m src.app
```

## Run with Docker (portable across OSes)

Docker is the easiest way for others to run this regardless of OS — no Python,
venv, or model download on their side. The embedding model is baked into the
image at build time; the LLM key is passed at runtime (never baked in).

```bash
# 1. Build the image (downloads deps + embedding model into the image)
docker compose build          # or: docker build -t agentic-rag .

# 2. Put your key in .env (same file as native runs; see "Configure .env")

# 3. Run
docker compose run --rm rag "What is Lionel Messi's playing style?"
docker compose run --rm rag            # all 4 sample queries

# Without compose:
docker run --rm --env-file .env agentic-rag "Tell me about the 2005 final"
```

- `.env` is loaded at runtime and excluded from the image via `.dockerignore` —
  the key never ends up baked into a layer.
- The image installs **CPU-only** PyTorch, so it runs anywhere without a GPU.
- First build takes a few minutes (torch + model download); later runs are fast.

### Sample queries

1. `What is Lionel Messi's playing style?`
2. `Tell me about the 2005 Champions League final.`
3. `Compare Liverpool and Manchester United's history and rivalry.` — multi-chunk synthesis
4. `that famous istanbul comeback game` — deliberately vague, exercises the
   retriever's query-reformulation step.

### Verifying retrieval without any API key

The retrieval mechanism (chunking + local embeddings + cosine search) needs no
LLM and no API key. To sanity-check it on its own:

```powershell
python -m src.rag.retriever
```

This embeds `data/raw/knowledge_base.txt` with `sentence-transformers`
(`all-MiniLM-L6-v2`, downloaded once from Hugging Face and cached locally) and
prints the top matches for a few hardcoded test queries.

---

## Design notes

- **Embeddings.** `sentence-transformers/all-MiniLM-L6-v2` runs fully locally
  (no API key), so the retrieval half is independently testable even before an
  LLM key exists. All chunks are embedded once at startup (lazy singleton index)
  and kept in memory as a numpy array; search is a single normalized dot product
  (cosine similarity) plus `argsort`.
- **Chunking.** `knowledge_base.txt` is split on `## Section` headings, so each
  chunk is a complete player profile, club history, match report, or commentary
  block — never a mid-sentence fragment.
- **Why aggregation queries are out of scope.** The knowledge base is
  descriptive prose, not a stats database. Semantic search suits descriptive
  questions ("what is X's playing style", "tell me about match Y") but not
  numeric aggregation ("total goals per season") — that needs structured data
  and text-to-SQL over a real database, out of scope for a plain `.txt` KB. The
  four sample queries were chosen to fit descriptive retrieval.
- **Package naming.** The `src/agent/` folder is **singular** on purpose: the
  `openai-agents` SDK imports as top-level `agents`, so a folder named `agents/`
  would shadow it and break `from agents import Runner`.

---

## Screenshots — what the agent can do

Across these runs the two-agent pipeline demonstrates:

- **Grounded single-topic answers** — retrieves the right match/club chunks and
  writes a structured report using only what the knowledge base supports.
- **Comparison & decomposition** — a "compare X and Y" question is split into
  separate searches, then merged into one non-redundant answer.
- **Robustness to terse / colloquial input** — lowercase, informal queries
  (`man united history`, `Compare the liverpool and man united rivalry and the
  el classico`) still retrieve the correct sections.
- **One pipeline, two surfaces** — identical behaviour whether run from the CLI
  (`python -m src.main`) or the Gradio web UI (`python -m src.app`).

### Terminal (CLI)

`python -m src.main "Tell me about the 2005 Champions League final."` — grounded
match report built from the match + live-commentary chunks:

![CLI — 2005 Champions League final](docs/screenshots/terminal_example_1.png)

`python -m src.main "Compare Liverpool and Manchester United's history and rivalry."`
— multi-chunk synthesis across both club histories and the rivalry section:

![CLI — compare Liverpool and Manchester United](docs/screenshots/terminal_example_2.png)

`python -m src.main "Compare the liverpool and man united rivalry and the el classico."`
— colloquial, cross-topic ask; the retriever decomposes it and pulls both the
English rivalry and El Clásico to compare:

![CLI — rivalry vs El Clásico](docs/screenshots/terminal_example_3.png)

### Web UI (Gradio)

`Ronaldo and Messi playing style` — a comparison synthesized from two separate
player-profile chunks:

![UI — Ronaldo and Messi playing style](docs/screenshots/ui_example_1.png)

`man united history` — a terse two-word query answered with the club's eras and
honours:

![UI — Manchester United history](docs/screenshots/ui_example_2.png)

---

## Future improvements

Natural next steps beyond the current lightweight loop:

- **Hybrid retrieval.** Combine semantic search with keyword/BM25 so exact names
  and rare tokens (specific players, dates) match reliably alongside meaning.
- **Reranking.** Add a cross-encoder reranker over the top-k candidates for
  higher precision before handing snippets to the writer.
- **Structured queries.** Pair the prose KB with a stats table + text-to-SQL
  tool so numeric/aggregation questions ("most league titles", "goals per
  season") — currently out of scope — can be answered exactly.
- **Conversation memory.** Keep chat history so follow-up questions ("what about
  his time at Barcelona?") resolve in context across turns.
- **Citations & output guardrail.** Surface each claim's `source_line` in the
  final answer and add an output guardrail that regenerates if a statement isn't
  grounded in the retrieved snippets.
- **Automated ingestion.** Load PDFs/HTML into `data/raw/`, chunk into
  `data/processed/`, and persist embeddings in a vector store so the KB can grow
  without code changes.
- **Streaming + progress in the UI.** Stream the answer token-by-token and show
  a loading state, so a slow first query gives immediate visual feedback.
- **Evaluation harness.** A small test set scoring retrieval relevance and
  answer groundedness, to catch regressions as the KB or prompts change.

## Verification status

The full end-to-end pipeline has been run successfully on **Google Gemini**
(`gemini-3.5-flash`) for all 4 sample queries — the Data Retriever searches the
knowledge base, hands structured snippets to the Report Generator, and the
writer produces a grounded, well-formatted answer. The vague query (#4) is
correctly reformulated to find the 2005 final, and query #3 synthesizes across
multiple chunks (both clubs, both European finals, key players).

Also verified independently of any LLM:

- All dependencies install cleanly into a fresh `.venv`.
- `python -m src.rag.retriever` runs standalone (no API key) and returns
  correctly-ranked snippets for football queries.
- `main.py` fails gracefully with a precise, actionable message when `.env` /
  the API key is missing, instead of an unhandled traceback.
