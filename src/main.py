"""CLI entry point: run one query end-to-end through the two-agent RAG system.

Usage (run as a module from the repo root):
    python -m src.main "What is Lionel Messi's playing style?"
    python -m src.main --list-samples
    python -m src.main            # runs all 4 sample queries

This requires a configured LLM (Azure OpenAI by default -- see .env.example).
If the configuration/API key is missing, this fails with a clear, actionable
message instead of a raw traceback (retrieval itself needs no API key at all;
see retrieval.py's __main__ block or the README for a key-free smoke test).
"""

from __future__ import annotations

import argparse
import os
import sys

# Quiet the sentence-transformers / HF Hub load noise (progress bars + the
# "unauthenticated requests" notice) for clean output. Set before those imports.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Model is cached after first run; offline mode skips the hub auth check that
# prints the "unauthenticated requests to the HF Hub" warning. First-ever run
# needs network to download the model -- see README.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import logging

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from agents import Runner, set_tracing_disabled

from src.agent.nodes import RAGContext, build_agents
from src.utils.config import ConfigError, describe_provider, get_model

# Force UTF-8 stdout so accents (Atatürk, Šmicer, Solskjær) and em-dashes render
# correctly on Windows consoles (which default to cp1252).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# We don't use OpenAI's hosted tracing; disable it to silence the repeated
# "OPENAI_API_KEY is not set, skipping trace export" notices.
set_tracing_disabled(True)

SAMPLE_QUERIES = [
    "What is Lionel Messi's playing style?",
    "Tell me about the 2005 Champions League final.",
    "Compare Liverpool and Manchester United's history and rivalry.",
    "that famous istanbul comeback game",  # vague, tests query reformulation
]


def run_query(query: str) -> str:
    """Run the full Data Retriever -> Report Generator pipeline for one query."""
    model = get_model()
    data_retriever, _report_generator = build_agents(model)
    context = RAGContext()
    result = Runner.run_sync(data_retriever, query, context=context)
    return result.final_output


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Agentic RAG over a football knowledge base: a Data Retriever agent "
            "searches knowledge_base.txt and hands raw snippets to a Report "
            "Generator agent, which synthesizes the final answer."
        ),
        epilog="Sample queries:\n  " + "\n  ".join(f'"{q}"' for q in SAMPLE_QUERIES),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="The question to ask. If omitted, all sample queries are run in sequence.",
    )
    parser.add_argument(
        "--list-samples",
        action="store_true",
        help="Print the sample queries and exit.",
    )
    args = parser.parse_args()

    if args.list_samples:
        for q in SAMPLE_QUERIES:
            print(q)
        return 0

    queries = [args.query] if args.query else SAMPLE_QUERIES

    try:
        print(f"LLM provider: {describe_provider()}\n")
    except Exception:
        pass  # describe_provider() is best-effort; real validation happens in get_model().

    for q in queries:
        print("=" * 80)
        print(f"QUERY: {q}")
        print("=" * 80)
        try:
            answer = run_query(q)
        except ConfigError as e:
            print(
                "\n[Configuration error] Cannot run the LLM pipeline:\n"
                f"  {e}\n\n"
                "This is expected until the Azure OpenAI subscription key (or an "
                "alternative provider's key) is added to `.env`. See README.md for "
                "setup instructions. Retrieval itself works without any key -- try:\n"
                "  python -m src.rag.retriever\n"
            )
            return 1
        except Exception as e:  # noqa: BLE001 - top-level CLI guard, we want a clean message
            print(f"\n[Error] The agent run failed: {e}\n")
            return 1
        else:
            print(f"\n{answer}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
