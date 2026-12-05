"""CLI: python -m agent_harness.cli "<objective>" """

from __future__ import annotations

import argparse
import logging
import sys
from typing import Callable

from dotenv import load_dotenv

from agent_harness.config import API_KEY_ERROR, has_api_key
from agent_harness.harness import Harness, RunResult


def _print_pending(result: RunResult) -> None:
    print("\n=== Approval required ===")
    for action in result.pending_approval:
        args = action.args
        print(f"{action.tool}: [{args.get('severity')}] {args.get('title')}")
        print(f"  {args.get('description')}")


def main(
    argv: list[str] | None = None,
    harness: Harness | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(description="Run the operations assistant on an objective.")
    parser.add_argument("objective", help='e.g. "Check payment-api and open an incident if it is degraded"')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not args.objective.strip():
        print("Error: objective must not be empty", file=sys.stderr)
        return 1
    if harness is None:
        load_dotenv()
        if not has_api_key():
            print(f"Error: {API_KEY_ERROR}", file=sys.stderr)
            return 2
        harness = Harness()
        harness.warm_up()

    result = harness.start(args.objective)
    while result.status == "awaiting_approval":
        _print_pending(result)
        approved = input_fn("Approve? [y/N] ").strip().lower() in ("y", "yes")
        comment = None if approved else (input_fn("Reason (optional): ").strip() or None)
        result = harness.resume(result.run_id, approved=approved, comment=comment)

    print(f"\n{result.final_answer or ''}\n")
    print(f"status: {result.status} | steps: {result.steps} | run_id: {result.run_id}")
    print(f"trace:  {result.trace_path}")
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
