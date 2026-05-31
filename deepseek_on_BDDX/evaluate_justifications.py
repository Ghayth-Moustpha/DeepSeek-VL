import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from evaluation_utils import (
    ACTION_FAMILIES,
    bleu_n,
    diagnostic_tags,
    normalize_action_family,
    rouge_l,
    safe_mean,
    serialize_list,
)


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate BDDX generated driving justifications for paper-style reporting."
    )
    parser.add_argument(
        "--input-json",
        nargs="+",
        default=[str(script_dir / "justification_results.json")],
        help="One or more justification result JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(script_dir / "evaluation_outputs"),
        help="Directory for metrics_summary.json, per_sample_metrics.csv, and human_review_sheet.csv.",
    )
    parser.add_argument(
        "--benchmark-json",
        default=None,
        help="Optional benchmark split JSON. Manual-review ids are used for the human review sheet.",
    )
    parser.add_argument(
        "--human-review-size",
        type=int,
        default=150,
        help="Fallback number of rows for human review when no manual-review ids are provided.",
    )
    parser.add_argument(
        "--max-justification-words",
        type=int,
        default=90,
        help="Word threshold used for the too_long diagnostic tag.",
    )
    parser.add_argument(
        "--human-ratings-csv",
        default=None,
        help="Optional completed human_review_sheet.csv with rating columns filled in.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for fallback human-review sampling.",
    )
    return parser


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def result_items(results: dict) -> Iterable[tuple]:
    for video_id, item in results.items():
        if video_id.startswith("_") or not isinstance(item, dict):
            continue
        yield video_id, item


def infer_variant_name(path: Path, results: dict) -> str:
    metadata = results.get("_run_metadata", {})
    configured_name = metadata.get("variant_name")
    if configured_name:
        return str(configured_name)

    parts = [
        metadata.get("prompt_style"),
        f"{metadata.get('target_frames')}frames" if metadata.get("target_frames") is not None else None,
        metadata.get("reasoning_mode"),
        "self_corrected" if any(item.get("self_corrected") for _, item in result_items(results)) else None,
    ]
    joined = "_".join(str(part) for part in parts if part)
    return joined or path.stem


def try_meteor(reference: str, candidate: str) -> Optional[float]:
    try:
        from nltk.translate.meteor_score import meteor_score
    except Exception:
        return None

    try:
        return float(meteor_score([reference.split()], candidate.split()))
    except Exception:
        return None


def build_sentence_bert_scorer(rows: List[dict]):
    try:
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.util import cos_sim
    except Exception:
        return None

    try:
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None

    references = [row["ground_truth_justification"] for row in rows]
    candidates = [row["generated_justification"] for row in rows]
    reference_embeddings = model.encode(references, convert_to_tensor=True, show_progress_bar=False)
    candidate_embeddings = model.encode(candidates, convert_to_tensor=True, show_progress_bar=False)
    scores = []
    for index in range(len(rows)):
        scores.append(float(cos_sim(reference_embeddings[index], candidate_embeddings[index]).item()))
    return scores


def build_rows(input_paths: List[Path], max_justification_words: int) -> List[dict]:
    rows = []
    for input_path in input_paths:
        results = load_json(input_path)
        variant_name = infer_variant_name(input_path, results)
        run_summary = results.get("_summary", {})
        run_metadata = results.get("_run_metadata", {})

        for video_id, item in result_items(results):
            action = str(item.get("ground_truth_action", ""))
            reference = str(item.get("ground_truth_justification", ""))
            generated = str(item.get("generated_justification", ""))
            tags = diagnostic_tags(action, generated, max_justification_words=max_justification_words)
            row = {
                "variant_name": variant_name,
                "source_json": str(input_path),
                "video_id": video_id,
                "action_family": normalize_action_family(action),
                "ground_truth_action": action,
                "ground_truth_justification": reference,
                "generated_justification": generated,
                "num_frames": item.get("num_frames", ""),
                "selected_frame_indices": serialize_list(item.get("selected_frame_indices")),
                "frame_paths": serialize_list(item.get("frame_paths")),
                "validation_passed": bool(item.get("validation_passed", False)),
                "validation_errors": serialize_list(item.get("validation_errors")),
                "latency_sec": float(item.get("latency_sec") or 0.0),
                "output_word_count": len(generated.split()),
                "final_status": item.get("final_status", ""),
                "prompt_style": run_metadata.get("prompt_style", ""),
                "reasoning_mode": item.get("reasoning_mode", run_metadata.get("reasoning_mode", "")),
                "self_corrected": bool(item.get("self_corrected", False)),
                "diagnostic_tags": serialize_list(tags),
                "empty": "empty" in tags,
                "too_long": "too_long" in tags,
                "caption_style": "caption_style" in tags,
                "action_copying": "action_copying" in tags,
                "no_causal_marker": "no_causal_marker" in tags,
                "bleu_1": bleu_n(reference, generated, 1),
                "bleu_2": bleu_n(reference, generated, 2),
                "rouge_l": rouge_l(reference, generated),
                "meteor": try_meteor(reference, generated),
                "sentence_bert_similarity": None,
                "run_completion_rate": run_summary.get("completion_rate"),
            }
            rows.append(row)

    sbert_scores = build_sentence_bert_scorer(rows)
    if sbert_scores is not None:
        for row, score in zip(rows, sbert_scores):
            row["sentence_bert_similarity"] = score
    return rows


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def metric_mean(rows: List[dict], key: str) -> Optional[float]:
    values = [row.get(key) for row in rows if row.get(key) is not None]
    if not values:
        return None
    return safe_mean(float(value) for value in values)


def summarize_group(rows: List[dict]) -> dict:
    attempted = len(rows)
    completed = sum(1 for row in rows if row["final_status"] in {"ok", "oom_recovered"} or row["generated_justification"])
    return {
        "attempted": attempted,
        "completed": completed,
        "completion_rate": round(completed / max(1, attempted), 4),
        "format_validity_rate": round(
            sum(1 for row in rows if row["validation_passed"]) / max(1, attempted),
            4,
        ),
        "mean_output_words": round(metric_mean(rows, "output_word_count") or 0.0, 4),
        "mean_latency_sec": round(metric_mean(rows, "latency_sec") or 0.0, 4),
        "bleu_1": round(metric_mean(rows, "bleu_1") or 0.0, 4),
        "bleu_2": round(metric_mean(rows, "bleu_2") or 0.0, 4),
        "rouge_l": round(metric_mean(rows, "rouge_l") or 0.0, 4),
        "meteor": None if metric_mean(rows, "meteor") is None else round(metric_mean(rows, "meteor"), 4),
        "sentence_bert_similarity": (
            None
            if metric_mean(rows, "sentence_bert_similarity") is None
            else round(metric_mean(rows, "sentence_bert_similarity"), 4)
        ),
        "empty_rate": round(sum(1 for row in rows if row["empty"]) / max(1, attempted), 4),
        "caption_style_rate": round(sum(1 for row in rows if row["caption_style"]) / max(1, attempted), 4),
        "action_copying_rate": round(sum(1 for row in rows if row["action_copying"]) / max(1, attempted), 4),
        "no_causal_marker_rate": round(
            sum(1 for row in rows if row["no_causal_marker"]) / max(1, attempted),
            4,
        ),
    }


def build_summary(rows: List[dict], human_summary: Optional[dict]) -> dict:
    by_variant = defaultdict(list)
    for row in rows:
        by_variant[row["variant_name"]].append(row)

    variant_summaries = {}
    for variant, variant_rows in by_variant.items():
        by_family = {}
        for family in ACTION_FAMILIES:
            family_rows = [row for row in variant_rows if row["action_family"] == family]
            if family_rows:
                by_family[family] = summarize_group(family_rows)
        variant_summaries[variant] = {
            "overall": summarize_group(variant_rows),
            "by_action_family": by_family,
        }

    return {
        "variants": variant_summaries,
        "human_evaluation": human_summary
        or {
            "status": "not_provided",
            "note": "Fill human_review_sheet.csv and rerun with --human-ratings-csv to compute human metrics.",
        },
        "qualitative_examples": select_qualitative_examples(rows),
        "optional_metric_availability": {
            "meteor": any(row.get("meteor") is not None for row in rows),
            "sentence_bert_similarity": any(row.get("sentence_bert_similarity") is not None for row in rows),
        },
    }


def select_qualitative_examples(rows: List[dict], limit: int = 20) -> List[dict]:
    categories = [
        ("caption_style", lambda row: row["caption_style"]),
        ("action_copying", lambda row: row["action_copying"]),
        ("no_causal_marker", lambda row: row["no_causal_marker"]),
        ("high_similarity", lambda row: (row.get("sentence_bert_similarity") or row["rouge_l"]) >= 0.55),
        ("low_similarity", lambda row: (row.get("sentence_bert_similarity") or row["rouge_l"]) <= 0.15),
    ]
    selected = []
    seen = set()
    for category, predicate in categories:
        for row in rows:
            key = (row["variant_name"], row["video_id"])
            if key in seen or not predicate(row):
                continue
            selected.append(
                {
                    "category": category,
                    "variant_name": row["variant_name"],
                    "video_id": row["video_id"],
                    "action_family": row["action_family"],
                    "ground_truth_action": row["ground_truth_action"],
                    "ground_truth_justification": row["ground_truth_justification"],
                    "generated_justification": row["generated_justification"],
                    "diagnostic_tags": row["diagnostic_tags"],
                }
            )
            seen.add(key)
            break
        if len(selected) >= limit:
            break

    for row in rows:
        if len(selected) >= limit:
            break
        key = (row["variant_name"], row["video_id"])
        if key in seen:
            continue
        selected.append(
            {
                "category": "representative",
                "variant_name": row["variant_name"],
                "video_id": row["video_id"],
                "action_family": row["action_family"],
                "ground_truth_action": row["ground_truth_action"],
                "ground_truth_justification": row["ground_truth_justification"],
                "generated_justification": row["generated_justification"],
                "diagnostic_tags": row["diagnostic_tags"],
            }
        )
        seen.add(key)
    return selected


def build_human_review_rows(rows: List[dict], benchmark_json: Optional[Path], size: int, seed: int) -> List[dict]:
    wanted_ids = []
    if benchmark_json and benchmark_json.exists():
        benchmark = load_json(benchmark_json)
        wanted_ids = benchmark.get("manual_review_ids", [])

    if wanted_ids:
        wanted = set(wanted_ids)
        selected = [row for row in rows if row["video_id"] in wanted]
        if not selected:
            wanted_ids = []

    if not wanted_ids:
        rng = random.Random(seed)
        selected = rows[:]
        rng.shuffle(selected)
        selected = selected[: min(size, len(selected))]

    fields = [
        "variant_name",
        "video_id",
        "action_family",
        "frame_paths",
        "ground_truth_action",
        "ground_truth_justification",
        "generated_justification",
        "causal_correctness",
        "visual_grounding",
        "relevance_to_action",
        "fluency_conciseness",
        "hallucination",
        "overall_acceptability",
        "reviewer_id",
        "notes",
    ]
    return [{field: row.get(field, "") for field in fields} for row in selected]


def summarize_human_ratings(path: Optional[Path]) -> Optional[dict]:
    if not path or not path.exists():
        return None

    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None

    rating_fields = [
        "causal_correctness",
        "visual_grounding",
        "relevance_to_action",
        "fluency_conciseness",
    ]
    summary = {"rated_rows": len(rows)}
    for field in rating_fields:
        values = []
        for row in rows:
            try:
                values.append(float(row.get(field, "")))
            except ValueError:
                continue
        summary[f"mean_{field}"] = round(safe_mean(values), 4) if values else None

    hallucination_values = [row.get("hallucination", "").strip().lower() for row in rows]
    acceptability_values = [row.get("overall_acceptability", "").strip().lower() for row in rows]
    summary["hallucination_rate"] = round(
        sum(value in {"yes", "y", "true", "1"} for value in hallucination_values) / max(1, len(rows)),
        4,
    )
    summary["acceptability_rate"] = round(
        sum(value in {"yes", "y", "true", "1"} for value in acceptability_values) / max(1, len(rows)),
        4,
    )

    reviewers = {row.get("reviewer_id", "").strip() for row in rows if row.get("reviewer_id", "").strip()}
    summary["reviewer_count"] = len(reviewers) if reviewers else None
    summary["inter_annotator_agreement"] = (
        "not_computed_single_reviewer_or_missing_pairing"
        if len(reviewers) < 2
        else "not_computed_use_paired_review_rows_for_kappa_or_icc"
    )
    return summary


def main() -> None:
    args = build_arg_parser().parse_args()
    input_paths = [Path(path).resolve() for path in args.input_json]
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = build_rows(input_paths, max_justification_words=args.max_justification_words)
    per_sample_fields = [
        "variant_name",
        "source_json",
        "video_id",
        "action_family",
        "ground_truth_action",
        "ground_truth_justification",
        "generated_justification",
        "num_frames",
        "selected_frame_indices",
        "validation_passed",
        "validation_errors",
        "latency_sec",
        "output_word_count",
        "final_status",
        "prompt_style",
        "reasoning_mode",
        "self_corrected",
        "diagnostic_tags",
        "empty",
        "too_long",
        "caption_style",
        "action_copying",
        "no_causal_marker",
        "bleu_1",
        "bleu_2",
        "rouge_l",
        "meteor",
        "sentence_bert_similarity",
    ]
    write_csv(output_dir / "per_sample_metrics.csv", rows, per_sample_fields)

    benchmark_path = Path(args.benchmark_json).resolve() if args.benchmark_json else None
    human_rows = build_human_review_rows(rows, benchmark_path, args.human_review_size, args.seed)
    human_fields = [
        "variant_name",
        "video_id",
        "action_family",
        "frame_paths",
        "ground_truth_action",
        "ground_truth_justification",
        "generated_justification",
        "causal_correctness",
        "visual_grounding",
        "relevance_to_action",
        "fluency_conciseness",
        "hallucination",
        "overall_acceptability",
        "reviewer_id",
        "notes",
    ]
    write_csv(output_dir / "human_review_sheet.csv", human_rows, human_fields)

    human_summary = summarize_human_ratings(
        Path(args.human_ratings_csv).resolve() if args.human_ratings_csv else None
    )
    summary = build_summary(rows, human_summary)
    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"Wrote {len(rows)} per-sample rows to {output_dir / 'per_sample_metrics.csv'}")
    print(f"Wrote {len(human_rows)} human-review rows to {output_dir / 'human_review_sheet.csv'}")
    print(f"Wrote summary to {output_dir / 'metrics_summary.json'}")


if __name__ == "__main__":
    main()
