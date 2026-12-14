"""Run the pipeline over eval/cases.csv and report top-1 accuracy per branch and overall.

Usage: uv run python eval/run_eval.py [eval/cases.csv]
"""
from __future__ import annotations

import asyncio
import csv
import difflib
import json
import time
import logging
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

from shazover.pipeline import identify

HERE = Path(__file__).parent


def norm(s: str) -> str:
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s.lower())
    return re.sub(r"\W+", " ", s).strip()


def similar(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    if not a or not b:
        return False
    return a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def match(title: str, artist: str, exp_title: str, exp_artist: str) -> bool:
    """Title must match; artist must match too if it is given in the case."""
    return similar(title, exp_title) and (not exp_artist or not artist or similar(artist, exp_artist))


def resolve(path: str) -> Path:
    if path.startswith(("http://", "https://")):
        suffix = Path(path.split("?")[0]).suffix or ".mp3"
        dst = Path(tempfile.mkstemp(suffix=suffix)[1])
        urllib.request.urlretrieve(path, dst)
        return dst
    p = Path(path)
    return p if p.is_absolute() else HERE / p


def read_cases(path: Path) -> list[dict]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return list(csv.DictReader(lines))


async def main(cases_path: Path) -> None:
    logging.basicConfig(level=logging.WARNING)
    cases = read_cases(cases_path)
    if not cases:
        sys.exit(f"no cases in {cases_path}")
    hits = {"A": 0, "B": 0, "final": 0, "any": 0, "alt3": 0}
    out_path = HERE / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    total = 0
    for case in cases:
        try:
            src = resolve(case["path"])
            r = await identify(src)
        except Exception as e:
            print(f"[ERR ] {case['path']}: {e}")
            total += 1
            continue
        total += 1
        exp_t, exp_a = case["title"], case.get("artist", "")
        top = {br.name: (br.candidates[0] if br.candidates else None) for br in r.branches}
        ok = {k: bool(c and match(c.title, c.artist, exp_t, exp_a)) for k, c in top.items()}
        ok_final = bool(r.title) and match(r.title, r.artist, exp_t, exp_a)
        any_branch = any(
            match(c.title, c.artist, exp_t, exp_a) for br in r.branches for c in br.candidates)
        for k in ("A", "B"):
            hits[k] += ok.get(k, False)
        hits["final"] += ok_final
        hits["any"] += any_branch
        in_top3 = ok_final or any(match(x.title, x.artist, exp_t, exp_a) for x in r.alternatives)
        hits["alt3"] += in_top3
        # which stage lost the answer: recall = any candidate right; judge_lost = recall but final wrong
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "path": case["path"], "expected": [exp_t, exp_a], "final_ok": ok_final, "recall": any_branch,
                "judge_lost": any_branch and not ok_final, "result": r.model_dump(),
            }, ensure_ascii=False) + "\n")
        print(f"[{'OK  ' if ok_final else 'FAIL'}] {case['path']}\n"
              f"        expected: {exp_t} — {exp_a}\n"
              f"        final:    {r.title} — {r.artist} ({r.confidence:.2f}){' uncertain' if r.uncertain else ''}"
              f"{' ERR ' + r.error if r.error else ''}\n"
              f"        A top1: {top.get('A') and top['A'].title!r} ok={ok.get('A')}  "
              f"B top1: {top.get('B') and top['B'].title!r} ok={ok.get('B')}")
    print(f"\nPer-case details (transcripts, candidates, judge signals): {out_path}")
    print(f"\nCases: {total}")
    for name, label in (("A", "Branch A (lyrics) top-1"), ("B", "Branch B (audio LLM) top-1"),
                        ("any", "Any branch candidate (recall ceiling)"), ("alt3", "Final or in shown alternatives (top-3)"),
                        ("final", "FINAL (judge) top-1")):
        print(f"{label:42s} {hits[name]}/{total} = {hits[name] / total:.0%}")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cases.csv"))
