"""Minimal web UI for the Agentic RAG system.

A single text box: the user types a football question, the two-agent pipeline
(Data Retriever -> Report Generator) runs, and the synthesized answer is shown
as formatted Markdown. Reuses `run_query` from main.py, so the UI and the CLI
share exactly the same pipeline.

Run (as a module from the repo root):
    python -m src.app
then open http://localhost:7860
"""

from __future__ import annotations

import gradio as gr

# Importing main runs its module-level setup (UTF-8 stdout, tracing disabled,
# HF offline/quiet env) and gives us the shared pipeline entry point.
from src.main import SAMPLE_QUERIES, describe_provider, run_query
from src.utils.config import ConfigError


def answer(query: str) -> str:
    """Run one query through the pipeline and return a Markdown answer."""
    if not query or not query.strip():
        return "_Please enter a question._"
    try:
        return run_query(query.strip())
    except ConfigError as e:
        return f"**Configuration error:** {e}\n\nCheck your `.env` (see README)."
    except Exception as e:  # noqa: BLE001 - surface any runtime error in the UI
        return f"**Error:** {e}"


def build_ui() -> gr.Blocks:
    try:
        provider = describe_provider()
    except Exception:  # noqa: BLE001 - best-effort banner only
        provider = "unconfigured"

    with gr.Blocks(title="Agentic RAG - Football Knowledge Base") as demo:
        gr.Markdown(
            "# ⚽ Agentic RAG - Football Knowledge Base\n"
            "Ask a question. A **Data Retriever** agent searches the knowledge "
            "base and hands snippets to a **Report Generator** agent, which "
            "writes the answer.\n\n"
            f"*LLM provider: {provider}*"
        )
        with gr.Row():
            query = gr.Textbox(
                label="Your question",
                placeholder="e.g. What is Lionel Messi's playing style?",
                lines=2,
                scale=4,
            )
            submit = gr.Button("Ask", variant="primary", scale=1)

        out = gr.Markdown(label="Answer")

        gr.Examples(examples=[[q] for q in SAMPLE_QUERIES], inputs=query)

        submit.click(fn=answer, inputs=query, outputs=out)
        query.submit(fn=answer, inputs=query, outputs=out)

    return demo


if __name__ == "__main__":
    # 0.0.0.0 so it's reachable when running inside Docker with a mapped port.
    build_ui().launch(server_name="0.0.0.0", server_port=7860)
