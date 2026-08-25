"""Pick SIMILARITY_THRESHOLD from evidence instead of guessing.

The evidence gate is a cosine-similarity floor. Set it too low and unrelated text is
passed to the answer agent; too high and answerable questions get refused. The right
value depends on the embedding model and the corpus, so sweep it:

    python -m evaluation.tune_threshold

For each candidate threshold this reports, over the labelled dataset:

  page_recall    fraction of answerable questions where at least one chunk from an
                 expected page was retrieved
  page_precision fraction of retrieved chunks that came from an expected page
  refusals       answerable questions that would return nothing (false refusals)
  noise_leak     unanswerable questions that would still return chunks

A good threshold keeps page_recall high while driving noise_leak to zero.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from evaluation.client import search

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("tune")

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset.json"
RESULTS_DIR = ROOT / "results"

CANDIDATES = [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
TOP_K = 8


def main() -> None:
    samples = json.loads(DATASET.read_text(encoding="utf-8"))["samples"]

    # Retrieve once per question with no floor, then apply thresholds offline.
    logger.info("Retrieving candidates for %d questions...", len(samples))
    retrieved: Dict[str, List[Dict[str, Any]]] = {}
    for sample in samples:
        retrieved[sample["id"]] = search(sample["question"], top_k=TOP_K, min_score=0.0)

    rows = []
    for threshold in CANDIDATES:
        hits = misses = 0
        precision_num = precision_den = 0
        refusals = 0
        noise_leak = 0

        for sample in samples:
            kept = [c for c in retrieved[sample["id"]] if (c.get("score") or 0) >= threshold]

            if sample.get("unanswerable"):
                if kept:
                    noise_leak += 1
                continue

            expected = set(sample.get("expected_pages") or [])
            if not kept:
                refusals += 1
                misses += 1
                continue

            pages = {c.get("page_number") for c in kept}
            if expected & pages:
                hits += 1
            else:
                misses += 1

            precision_den += len(kept)
            precision_num += sum(1 for c in kept if c.get("page_number") in expected)

        answerable = hits + misses
        rows.append(
            {
                "threshold": threshold,
                "page_recall": round(hits / answerable, 3) if answerable else 0.0,
                "page_precision": round(precision_num / precision_den, 3) if precision_den else 0.0,
                "false_refusals": refusals,
                "noise_leak": noise_leak,
                "avg_chunks": round(precision_den / answerable, 2) if answerable else 0.0,
            }
        )

    print()
    print(f"{'thresh':>7} {'recall':>7} {'prec':>7} {'refusals':>9} {'noise':>6} {'avg_chunks':>11}")
    print("-" * 52)
    for row in rows:
        print(
            f"{row['threshold']:>7.2f} {row['page_recall']:>7.3f} {row['page_precision']:>7.3f} "
            f"{row['false_refusals']:>9} {row['noise_leak']:>6} {row['avg_chunks']:>11.2f}"
        )

    # Letting unanswerable questions through is the worse failure: it produces a
    # confident answer with no basis. So eliminate noise first, then maximise recall,
    # then precision. Only if no threshold silences the noise do we fall back to
    # ranking on recall alone.
    quiet = [r for r in rows if r["noise_leak"] == 0]
    pool = quiet or rows
    best = max(pool, key=lambda r: (r["page_recall"], r["page_precision"], -r["threshold"]))

    print()
    print(f"Recommended SIMILARITY_THRESHOLD={best['threshold']:.2f}")
    print(
        f"  page_recall={best['page_recall']:.3f}  page_precision={best['page_precision']:.3f}  "
        f"false_refusals={best['false_refusals']}  noise_leak={best['noise_leak']}"
    )
    if not quiet:
        print("  WARNING: no threshold silences the unanswerable questions on this "
              "corpus - unrelated queries will still return chunks.")
    elif best["false_refusals"]:
        print(f"  {best['false_refusals']} answerable question(s) would be refused at this "
              f"threshold; inspect them before lowering it, since lowering also "
              f"re-admits noise.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "threshold_sweep.json"
    out.write_text(json.dumps({"top_k": TOP_K, "rows": rows, "recommended": best}, indent=2))
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
