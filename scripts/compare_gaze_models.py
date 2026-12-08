"""Judge a fine-tuned checkpoint against the gates, without room for wishful reading.

The gates were fixed before any training existed, because a consistency
objective can always buy steadiness by giving up accuracy and it is far too
easy to let whichever number improved become the headline afterwards. This
applies them mechanically:

  jitter          must improve by at least 15%
  still accuracy  must not worsen by more than 5%
  motion          must not worsen by more than 5%
  bias            must not grow by more than 5%

`motion` is a relative guard rail only. Its absolute value is inflated
because the harness stands in a single fixed rotation for production's
pose-dependent ray corrector, and that difference only bites when the head
turns -- but both models are scored through exactly the same stand-in, so the
comparison is fair even though the number is not production's.

`sensitivity` is reported without a gate. It is the mechanism being treated
rather than an outcome, and a checkpoint that lowered it while failing
everything else would have proved the objective works and the trade does not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GATES = (
    ("jitter_F", "deg", -15.0, "improve at least 15%"),
    ("still", "px", 5.0, "worsen at most 5%"),
    ("motion", "px", 5.0, "worsen at most 5%"),
    ("bias", "px", 5.0, "grow at most 5%"),
)
REPORTED = (("jitter_D", "deg"), ("sensitivity", "deg/px"), ("train", "px"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    arguments = parser.parse_args()

    baseline = json.loads(arguments.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(arguments.candidate.read_text(encoding="utf-8"))

    print(f"{arguments.candidate.stem} against {arguments.baseline.stem}")
    print(f"\n  {'metric':<20s}{'old':>10s}{'new':>10s}{'change':>9s}{'gate':>8s}  requirement")
    passed = True
    for name, unit, limit, requirement in GATES:
        old, new = float(baseline[name]), float(candidate[name])
        change = 100.0 * (new - old) / old if old else float("nan")
        ok = change <= limit
        passed = passed and ok
        print(
            f"  {name + ', ' + unit:<20s}{old:10.3f}{new:10.3f}{change:8.0f}%"
            f"{'  pass' if ok else '  FAIL':>8s}  {requirement}"
        )
    print()
    for name, unit in REPORTED:
        old, new = float(baseline[name]), float(candidate[name])
        change = 100.0 * (new - old) / old if old else float("nan")
        print(f"  {name + ', ' + unit:<20s}{old:10.3f}{new:10.3f}{change:8.0f}%   reported only")

    print(f"\n  verdict: {'ACCEPT' if passed else 'REJECT'}")


if __name__ == "__main__":
    main()
