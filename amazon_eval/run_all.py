"""
Run AMARS then external baselines on Amazon Video Games.

Usage:
    python -m amazon_eval.run_all
    python -m amazon_eval.run_all --quick
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from amazon_eval.run_amars import run_amazon_amars
from amazon_eval.run_external import run_amazon_external


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument(
        "--models",
        nargs="+",
        default=["ncf", "lightfm", "multvae"],
        choices=["ncf", "lightfm", "multvae"],
    )
    args = p.parse_args(argv)
    print(">>> Step 1/2: AMARS on Amazon")
    run_amazon_amars(quick=args.quick)
    print("\n>>> Step 2/2: External baselines on Amazon")
    run_amazon_external(models=tuple(args.models), quick=args.quick)


if __name__ == "__main__":
    main()
