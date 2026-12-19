"""Local comparison of a base vs an adapted language model on the HELD-OUT example set.

Both models must be served by the local Ollama instance (e.g. `qwen2.5:3b` and an imported
adapted model tag). Metrics:
  semantic_preservation   share of outputs whose gloss alignment passes the same strict check
                          used in production (every confirmed gloss rendered, in order, no
                          undeclared content words for English)
  unsupported_token_rate  share of output words not traceable to a gloss or allowed function word
                          (English only; reported as null for Tamil)
  chrf                    character n-gram F-score (chrF, beta=2) against the reference text
  exact_match             normalized exact-match rate
  latency_ms              mean / p95 per request
No numbers are produced without actually running the models.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Awaitable, Callable

import numpy as np


def chrf(hypothesis: str, reference: str, n: int = 6, beta: float = 2.0) -> float:
    hyp = re.sub(r"\s+", " ", hypothesis.strip().lower())
    ref = re.sub(r"\s+", " ", reference.strip().lower())
    if not hyp or not ref:
        return 0.0
    precisions, recalls = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precisions.append(overlap / sum(h.values()))
        recalls.append(overlap / sum(r.values()))
    if not precisions:
        return 0.0
    p, r = float(np.mean(precisions)), float(np.mean(recalls))
    if p == 0 and r == 0:
        return 0.0
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


async def evaluate_model(
    examples: list[dict],
    generate: Callable[[list[str], str], Awaitable[dict]],
) -> dict[str, Any]:
    """examples: [{"glosses": [...], "target_language": "en", "text": reference}]
    generate(glosses, lang) -> {"text", "method", "warnings", "unsupported_words": int|None, "total_words": int|None}
    """
    preserved, chrfs, exact, latencies = [], [], [], []
    unsupported, total_words, failures = 0, 0, 0
    for ex in examples:
        t0 = time.perf_counter()
        try:
            out = await generate(ex["glosses"], ex["target_language"])
        except Exception:
            failures += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
        ok = out.get("method") == "llm"
        preserved.append(ok)
        hyp = out.get("text", "") if ok else ""
        chrfs.append(chrf(hyp, ex["text"]))
        exact.append(re.sub(r"\W+", " ", hyp.lower()).strip() == re.sub(r"\W+", " ", ex["text"].lower()).strip())
        if out.get("total_words") is not None:
            unsupported += out.get("unsupported_words", 0)
            total_words += out["total_words"]
    n = len(preserved)
    return {
        "examples": len(examples),
        "evaluated": n,
        "failures": failures,
        "semantic_preservation": round(float(np.mean(preserved)), 4) if n else None,
        "unsupported_token_rate": round(unsupported / total_words, 4) if total_words else None,
        "chrf": round(float(np.mean(chrfs)), 4) if chrfs else None,
        "exact_match": round(float(np.mean(exact)), 4) if exact else None,
        "latency_ms": {"mean": round(float(np.mean(latencies)), 1), "p95": round(float(np.percentile(latencies, 95)), 1)}
        if latencies else None,
    }
