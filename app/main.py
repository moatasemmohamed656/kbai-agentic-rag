"""Defines the command-line application entry point."""

import argparse
import sys
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from app.container import build_supervisor
from config.settings import load_settings
from core.errors import RagError
from core.state import AgentState


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description="Run the KBAI Agentic RAG pipeline.")
    parser.add_argument("--question", required=True, help="Question to answer.")
    parser.add_argument("--top-k", type=int, help="Number of retrieval candidates.")
    parser.add_argument("--retrieval-mode", help="semantic, keyword, or hybrid.")
    return parser


def print_result(state: AgentState, event_dicts: list[dict[str, Any]]) -> None:
    """Print the workflow outcome and execution events."""
    print(f"final_status: {state.final_status}")
    print(f"answer: {state.answer}")
    print(f"citations: {state.citations}")
    print("step\tagent_name\tstatus\tduration_ms\tdecision_summary")
    for event in event_dicts:
        print(f"{event['step']}\t{event['agent_name']}\t{event['status']}\t{event['duration_ms']:.3f}\t{event['decision_summary']}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the application and return a process exit code."""
    try:
        args = build_parser().parse_args(argv)
        overrides = {name: value for name, value in {"top_k": args.top_k, "retrieval_mode": args.retrieval_mode}.items() if value is not None}
        settings = load_settings(overrides)
        supervisor = build_supervisor(settings)
        state = AgentState(session_id=uuid4().hex, question=args.question)
        final_state, event_log = supervisor.run(state)
        print_result(final_state, event_log.to_dicts())
        return 0 if final_state.final_status == "answered" else 1
    except (RagError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
