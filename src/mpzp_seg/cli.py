"""Unified CLI entrypoint (`mpzp-seg predict | train | eval | harvest`)."""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: mpzp-seg <predict|train|eval|harvest> [args...]")
        return 0
    cmd = sys.argv[1]
    sys.argv = [f"mpzp-seg {cmd}", *sys.argv[2:]]
    if cmd == "predict":
        from mpzp_seg.polygonize import main as fn
    elif cmd == "train":
        from mpzp_seg.train import main as fn
    elif cmd == "eval":
        from mpzp_seg.eval import main as fn
    elif cmd == "harvest":
        from mpzp_seg.harvest import main as fn
    else:
        print(f"Unknown subcommand: {cmd}", file=sys.stderr)
        return 2
    return fn()


if __name__ == "__main__":
    sys.exit(main())
