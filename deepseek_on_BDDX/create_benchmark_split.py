import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from bddx_reader import BDDXFramesReader
from evaluation_utils import ACTION_FAMILIES, normalize_action_family


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    processed_dir = script_dir / "BDDX_Processed"

    parser = argparse.ArgumentParser(description="Create a fixed BDDX benchmark split.")
    parser.add_argument(
        "--dataset-json",
        default=str(processed_dir / "bddx_dataset.json"),
        help="Path to the processed BDDX dataset JSON.",
    )
    parser.add_argument(
        "--output-json",
        default=str(script_dir / "benchmark_split.json"),
        help="Path to save the benchmark split JSON.",
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=1000,
        help="Number of videos to include in the benchmark subset.",
    )
    parser.add_argument(
        "--manual-review-size",
        type=int,
        default=150,
        help="Number of benchmark videos to flag for manual review.",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable action-family stratification and sample uniformly.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used to sample the benchmark ids.",
    )
    return parser


def allocate_family_quotas(family_to_ids: dict, target_size: int) -> dict:
    total = sum(len(ids) for ids in family_to_ids.values())
    if total == 0:
        return {family: 0 for family in ACTION_FAMILIES}

    quotas = {}
    remainders = []
    for family in ACTION_FAMILIES:
        exact = target_size * len(family_to_ids.get(family, [])) / total
        quota = min(len(family_to_ids.get(family, [])), int(exact))
        quotas[family] = quota
        remainders.append((exact - quota, family))

    remaining = target_size - sum(quotas.values())
    for _, family in sorted(remainders, reverse=True):
        if remaining <= 0:
            break
        available = len(family_to_ids.get(family, [])) - quotas[family]
        if available <= 0:
            continue
        quotas[family] += 1
        remaining -= 1

    while remaining > 0:
        progressed = False
        for family in ACTION_FAMILIES:
            available = len(family_to_ids.get(family, [])) - quotas[family]
            if available <= 0:
                continue
            quotas[family] += 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return quotas


def build_stratified_split(reader: BDDXFramesReader, args: argparse.Namespace) -> dict:
    rng = random.Random(args.seed)
    family_to_ids = defaultdict(list)
    for video_id, entry in reader:
        family = normalize_action_family(entry.get("action", ""))
        family_to_ids[family].append(video_id)

    for ids in family_to_ids.values():
        rng.shuffle(ids)

    sample_size = min(args.benchmark_size, len(reader.get_video_ids()))
    if args.no_stratify:
        benchmark_ids = reader.get_video_ids()
        benchmark_ids = rng.sample(benchmark_ids, sample_size) if sample_size < len(benchmark_ids) else benchmark_ids
    else:
        quotas = allocate_family_quotas(family_to_ids, sample_size)
        benchmark_ids = []
        for family in ACTION_FAMILIES:
            benchmark_ids.extend(family_to_ids.get(family, [])[: quotas.get(family, 0)])
        rng.shuffle(benchmark_ids)

    manual_review_size = min(args.manual_review_size, len(benchmark_ids))
    manual_review_ids = benchmark_ids[:manual_review_size]

    benchmark_family_counts = {family: 0 for family in ACTION_FAMILIES}
    manual_family_counts = {family: 0 for family in ACTION_FAMILIES}
    for video_id in benchmark_ids:
        family = normalize_action_family(reader.get_action(video_id))
        benchmark_family_counts[family] += 1
    for video_id in manual_review_ids:
        family = normalize_action_family(reader.get_action(video_id))
        manual_family_counts[family] += 1

    return {
        "benchmark_ids": benchmark_ids,
        "manual_review_ids": manual_review_ids,
        "seed": args.seed,
        "stratified_by": None if args.no_stratify else "normalized_action_family",
        "benchmark_size": len(benchmark_ids),
        "manual_review_size": len(manual_review_ids),
        "action_families": ACTION_FAMILIES,
        "benchmark_family_counts": benchmark_family_counts,
        "manual_review_family_counts": manual_family_counts,
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    reader = BDDXFramesReader(args.dataset_json)
    payload = build_stratified_split(reader, args)

    output_path = Path(args.output_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"Saved benchmark split to {output_path}")
    print(f"Benchmark clips: {payload['benchmark_size']}")
    print(f"Human-review clips: {payload['manual_review_size']}")
    print(f"Family counts: {payload['benchmark_family_counts']}")


if __name__ == "__main__":
    main()
