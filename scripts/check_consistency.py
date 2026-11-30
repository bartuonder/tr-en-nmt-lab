"""Check that the README, the report and the model card agree with the results files.

Each must equal its template filled from ``results/``, and the hand-written text of the
templates must not state numbers of its own. Run from the repository root.
"""

import sys

from nmt.documents import check_documents


def main() -> int:
    problems = check_documents()
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problems found" if problems else "documents match the results")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
