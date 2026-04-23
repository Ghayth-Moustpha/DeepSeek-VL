import argparse
import json
import random
from pathlib import Path

from bddx_reader import BDDXFramesReader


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
        default=50,
        help="Number of videos to include in the benchmark subset.",
    )
    parser.add_argument(
        "--manual-review-size",
        type=int,
        default=20,
        help="Number of benchmark videos to flag for manual review.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used to sample the benchmark ids.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    reader = BDDXFramesReader(args.dataset_json)
    video_ids = reader.get_video_ids()
    sample_size = min(args.benchmark_size, len(video_ids))
    benchmark_ids = random.sample(video_ids, sample_size) if sample_size < len(video_ids) else video_ids
    manual_review_size = min(args.manual_review_size, len(benchmark_ids))

    payload = {
        "benchmark_ids": benchmark_ids,
        "manual_review_ids": benchmark_ids[:manual_review_size],
        "seed": args.seed,
    }

    output_path = Path(args.output_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"Saved benchmark split to {output_path}")


if __name__ == "__main__":
    main()
