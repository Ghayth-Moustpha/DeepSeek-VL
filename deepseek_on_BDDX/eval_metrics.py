from typing import List, Dict, Tuple, Optional

try:
    import sacrebleu
except Exception:
    sacrebleu = None

try:
    from nltk.translate import meteor_score
except Exception:
    meteor_score = None

try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None


def compute_bleu(hyps: List[str], refs: List[str]) -> Optional[float]:
    if sacrebleu is None:
        return None
    # sacrebleu expects list of references as list[list[str]]
    return float(sacrebleu.corpus_bleu(hyps, [refs]).score)


def compute_meteor(hyps: List[str], refs: List[str]) -> Optional[float]:
    if meteor_score is None:
        return None
    scores = []
    for h, r in zip(hyps, refs):
        try:
            scores.append(meteor_score.single_meteor_score(r, h))
        except Exception:
            scores.append(0.0)
    return float(100.0 * sum(scores) / max(1, len(scores)))


def compute_rouge_l(hyps: List[str], refs: List[str]) -> Optional[float]:
    if rouge_scorer is None:
        return None
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for h, r in zip(hyps, refs):
        try:
            s = scorer.score(r, h)["rougeL"].fmeasure
            scores.append(s)
        except Exception:
            scores.append(0.0)
    return float(100.0 * sum(scores) / max(1, len(scores)))


HALLU_TERMS = [
    "traffic light",
    "red light",
    "green light",
    "stop sign",
    "traffic rules",
]


def hallucination_rate(generated: List[str], references: List[str]) -> Dict[str, float]:
    """Return diagnostics: fraction of examples where a hallucinated traffic-control mention appears."""
    total = len(generated)
    hallu_count = 0
    for gen, ref in zip(generated, references):
        g = gen.lower()
        r = (ref or "").lower()
        for term in HALLU_TERMS:
            if term in g and term not in r:
                hallu_count += 1
                break
    return {"hallucination_rate": hallu_count / max(1, total), "count": hallu_count, "total": total}


def compute_all(hyps: List[str], refs: List[str]) -> Dict[str, Optional[float]]:
    return {
        "BLEU": compute_bleu(hyps, refs),
        "METEOR": compute_meteor(hyps, refs),
        "ROUGE-L": compute_rouge_l(hyps, refs),
        "Hallucination": hallucination_rate(hyps, refs),
        "CIDEr": None,
    }


__all__ = [
    "compute_bleu",
    "compute_meteor",
    "compute_rouge_l",
    "hallucination_rate",
    "compute_all",
]
