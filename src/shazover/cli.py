from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from .pipeline import identify


def main() -> None:
    ap = argparse.ArgumentParser(prog="shazover.cli", description="Identify the original of a cover")
    ap.add_argument("file", type=Path)
    ap.add_argument("-q", "--quiet", action="store_true", help="only print final JSON")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    if not args.file.exists():
        sys.exit(f"file not found: {args.file}")

    result = asyncio.run(identify(args.file))
    if not args.quiet:
        for br in result.branches:
            print(f"\n=== Branch {br.name} ===", file=sys.stderr)
            print(f"error: {br.error}", file=sys.stderr)
            print(f"language: {br.language}", file=sys.stderr)
            print(f"transcript: {br.transcript[:400]}", file=sys.stderr)
            print(f"debug: {br.debug}", file=sys.stderr)
            for c in br.candidates:
                print(f"  - {c.title} — {c.artist} ({c.confidence:.2f}) {c.note}", file=sys.stderr)
        print("\n=== Final ===", file=sys.stderr)
    for label, path in result.artifacts.items():
        print(f"processed audio: {path}", file=sys.stderr)
    print(result.model_dump_json(indent=2, exclude={"branches"}))


if __name__ == "__main__":
    main()
