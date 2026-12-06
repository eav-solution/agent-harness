"""CLI: python -m agent_harness.cli "<objective>" """

from __future__ import annotations

import argparse
import logging
import sys
from typing import Callable

from dotenv import load_dotenv

from agent_harness.config import missing_api_key
from agent_harness.harness import Harness


def main(argv: list[str] | None = None, harness: Harness | None = None,
         input_fn: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(description="Run the operations assistant on an objective.")
    parser.add_argument("objective", help='e.g. "Check payment-api and open an incident if it is degraded"')
    objective = parser.parse_args(argv).objective
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not objective.strip():
        print("Error: objective must not be empty", file=sys.stderr)
        return 1
    if harness is None:
        load_dotenv()
        if error := missing_api_key():
            print(f"Error: {error}", file=sys.stderr)
            return 2
        harness = Harness()
        harness.warm_up()

    result = harness.start(objective)
    while result.status == "awaiting_approval":  # the human-in-the-loop step
        print("\n=== Approval required ===")
        for action in result.pending_approval:
            print(f"{action.tool}: [{action.args.get('severity')}] {action.args.get('title')}\n"
                  f"  {action.args.get('description')}")
        try:
            approved = input_fn("Approve? [y/N] ").strip().lower() in ("y", "yes")
            comment = None if approved else (input_fn("Reason (optional): ").strip() or None)
        except EOFError:  # no terminal to ask: never approve by default
            approved, comment = False, "No interactive input available to approve."
        result = harness.resume(result.run_id, approved=approved, comment=comment)

    print(f"\n{result.final_answer or ''}\n")
    print(f"status: {result.status} | steps: {result.steps} | run_id: {result.run_id}")
    print(f"trace:  {result.trace_path}")
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
