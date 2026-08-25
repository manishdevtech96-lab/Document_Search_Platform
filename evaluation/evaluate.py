"""RAGAs evaluation of the live Agentic RAG pipeline.

Runs every dataset question through the real ``/api/v1/chat`` endpoint, then scores
the answers and the contexts that were actually retrieved.

    python -m evaluation.evaluate                 # full run
    python -m evaluation.evaluate --limit 5       # smoke run
    python -m evaluation.evaluate --no-ragas      # latency + refusal metrics only

Metrics
  faithfulness       - is the answer supported by the retrieved context?
  answer_relevancy   - does the answer address the question?
  context_precision  - are the retrieved chunks the ones that were needed?
  context_recall     - was everything needed actually retrieved?

Plus performance (latency percentiles) and refusal correctness on the
deliberately unanswerable questions, which RAGAs does not cover.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from evaluation.client import ChatOutcome, ask, health

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("evaluate")

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset.json"
RESULTS_DIR = ROOT / "results"
CACHE = RESULTS_DIR / ".collection_cache.json"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
JUDGE_MODEL = os.getenv("RAGAS_JUDGE_MODEL", os.getenv("OLLAMA_LLM_MODEL", "llama3.2"))
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def load_dataset(limit: int | None = None) -> List[Dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    samples = data["samples"]
    return samples[:limit] if limit else samples


def load_cached(samples: List[Dict[str, Any]]):
    """Reuse a previous collection so judging can be re-run without re-querying."""
    if not CACHE.is_file():
        return None
    try:
        raw = json.loads(CACHE.read_text(encoding="utf-8"))
    except Exception:
        return None
    by_id = {row["id"]: row for row in raw}
    if not all(s["id"] in by_id for s in samples):
        return None
    logger.info("Reusing cached answers from %s", CACHE.name)
    return [(s, ChatOutcome(**by_id[s["id"]]["outcome"])) for s in samples]


def save_cache(pairs) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(
        json.dumps([{"id": s["id"], "outcome": o.__dict__} for s, o in pairs], indent=2),
        encoding="utf-8",
    )


def collect(samples: List[Dict[str, Any]]) -> List[tuple[Dict[str, Any], ChatOutcome]]:
    outcomes: List[tuple[Dict[str, Any], ChatOutcome]] = []
    for index, sample in enumerate(samples, 1):
        logger.info("[%d/%d] %s", index, len(samples), sample["question"][:70])
        outcome = ask(sample["question"])
        if outcome.error:
            logger.warning("   failed: %s", outcome.error)
        else:
            logger.info(
                "   %s via %s in %dms, %d sources",
                outcome.status, outcome.engine, outcome.latency_ms, len(outcome.sources),
            )
        outcomes.append((sample, outcome))
    return outcomes


def build_ragas_llm():
    from langchain_community.chat_models import ChatOllama
    from langchain_community.embeddings import OllamaEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    llm = ChatOllama(model=JUDGE_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.0)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


def run_ragas(pairs: List[tuple[Dict[str, Any], ChatOutcome]]) -> Dict[str, Any]:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.run_config import RunConfig
    from ragas.metrics import (
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )

    judge, embeddings = build_ragas_llm()

    scorable = [
        (s, o)
        for s, o in pairs
        if not s.get("unanswerable") and not o.error and o.contexts and o.answer
    ]
    if not scorable:
        logger.warning("Nothing scorable: every answerable question failed or returned no context.")
        return {"skipped": "no scorable samples"}

    # Ollama serves one request at a time by default, so parallel judgements queue
    # behind each other until they all time out. Serialise them, and give each a
    # budget sized for a local CPU model.
    run_config = RunConfig(
        timeout=int(os.getenv("RAGAS_TIMEOUT", "900")),
        max_workers=int(os.getenv("RAGAS_MAX_WORKERS", "1")),
        max_retries=2,
    )
    logger.info(
        "Scoring %d/%d samples with RAGAs (judge=%s, workers=%d)...",
        len(scorable), len(pairs), JUDGE_MODEL, run_config.max_workers,
    )
    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=s["question"],
                response=o.answer,
                retrieved_contexts=o.contexts,
                reference=s["ground_truth"],
            )
            for s, o in scorable
        ]
    )

    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(llm=judge),
            AnswerRelevancy(llm=judge, embeddings=embeddings),
            LLMContextPrecisionWithReference(llm=judge),
            LLMContextRecall(llm=judge),
        ],
        llm=judge,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    scores: Dict[str, Any] = {}
    try:
        for name, value in result._repr_dict.items():  # type: ignore[attr-defined]
            scores[name] = round(float(value), 4)
    except Exception:
        scores = {"raw": str(result)}
    scores["_scored_samples"] = len(scorable)
    return scores


def performance(pairs) -> Dict[str, Any]:
    latencies = [o.latency_ms for _, o in pairs if not o.error]
    if not latencies:
        return {}
    ordered = sorted(latencies)
    return {
        "requests": len(ordered),
        "latency_ms_min": ordered[0],
        "latency_ms_p50": int(statistics.median(ordered)),
        "latency_ms_p95": ordered[int(len(ordered) * 0.95) - 1] if len(ordered) > 1 else ordered[0],
        "latency_ms_max": ordered[-1],
        "latency_ms_mean": int(statistics.fmean(ordered)),
    }


def grounding(pairs) -> Dict[str, Any]:
    """Refusal correctness - a metric RAGAs cannot express."""
    unanswerable = [(s, o) for s, o in pairs if s.get("unanswerable")]
    answerable = [(s, o) for s, o in pairs if not s.get("unanswerable")]

    correct_refusals = sum(1 for _, o in unanswerable if o.refused)
    wrong_refusals = sum(1 for _, o in answerable if o.refused)
    errors = sum(1 for _, o in pairs if o.error)
    cited = sum(1 for s, o in answerable if not o.refused and not o.error and o.sources)

    return {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "correct_refusals": f"{correct_refusals}/{len(unanswerable)}" if unanswerable else "n/a",
        "false_refusals": f"{wrong_refusals}/{len(answerable)}" if answerable else "n/a",
        "answers_with_sources": f"{cited}/{len(answerable)}",
        "request_errors": errors,
        "engines": sorted({o.engine for _, o in pairs if o.engine}),
    }


def write_report(payload: Dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = payload["run"]["finished_at"].replace(":", "").replace("-", "")[:15]
    json_path = RESULTS_DIR / f"eval_{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    md = [
        "# RAG Evaluation Report",
        "",
        f"- Run: {payload['run']['finished_at']}",
        f"- Engine(s): {', '.join(payload['grounding']['engines']) or 'n/a'}",
        f"- Judge model: {payload['run']['judge_model']}",
        f"- Samples: {payload['run']['samples']}",
        "",
        "## RAGAs metrics",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for key, value in (payload.get("ragas") or {}).items():
        if not key.startswith("_"):
            md.append(f"| {key} | {value} |")
    md += ["", "## Performance", "", "| Metric | Value |", "|---|---|"]
    for key, value in (payload.get("performance") or {}).items():
        md.append(f"| {key} | {value} |")
    md += ["", "## Grounding", "", "| Metric | Value |", "|---|---|"]
    for key, value in payload["grounding"].items():
        md.append(f"| {key} | {value if not isinstance(value, list) else ', '.join(value)} |")
    md += ["", "## Per-question", "", "| id | status | engine | ms | sources | question |", "|---|---|---|---|---|---|"]
    for row in payload["samples"]:
        md.append(
            f"| {row['id']} | {row['status'] or row.get('error', '')} | {row['engine']} | "
            f"{row['latency_ms']} | {row['sources']} | {row['question'][:60]} |"
        )
    md_path = RESULTS_DIR / f"eval_{stamp}.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    return md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the live RAG pipeline with RAGAs.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N samples.")
    parser.add_argument("--no-ragas", action="store_true", help="Skip LLM-judged metrics.")
    parser.add_argument("--reuse", action="store_true",
                        help="Reuse cached answers instead of re-querying the API.")
    args = parser.parse_args()

    if not args.reuse:
        try:
            status = health()
            logger.info("API health: %s", status.get("status"))
        except Exception as exc:
            logger.error("Cannot reach the API: %s", exc)
            logger.error("Start it first:  uvicorn app.main:app --port 8000")
            return 2

    samples = load_dataset(args.limit)
    pairs = load_cached(samples) if args.reuse else None
    if pairs is None:
        pairs = collect(samples)
        save_cache(pairs)

    payload: Dict[str, Any] = {
        "run": {
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "samples": len(samples),
            "judge_model": JUDGE_MODEL if not args.no_ragas else "skipped",
        },
        "performance": performance(pairs),
        "grounding": grounding(pairs),
        "samples": [
            {
                "id": s["id"],
                "question": s["question"],
                "status": o.status,
                "engine": o.engine,
                "latency_ms": o.latency_ms,
                "sources": len(o.sources),
                "trace_id": o.trace_id,
                "answer": o.answer,
                "error": o.error,
            }
            for s, o in pairs
        ],
    }

    if not args.no_ragas:
        try:
            payload["ragas"] = run_ragas(pairs)
        except Exception as exc:
            logger.exception("RAGAs scoring failed")
            payload["ragas"] = {"error": f"{type(exc).__name__}: {exc}"}

    report = write_report(payload)
    logger.info("Report written to %s", report)
    print(json.dumps({k: payload[k] for k in ("performance", "grounding") if k in payload}, indent=2))
    if "ragas" in payload:
        print(json.dumps(payload["ragas"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
