import argparse
import json
from pathlib import Path


def load_results(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize_run(results: dict) -> dict:
    summary = results.get("_summary", {})
    run_metadata = results.get("_run_metadata", {})
    generated_items = [
        value
        for key, value in results.items()
        if not key.startswith("_") and isinstance(value, dict)
    ]

    validation_pass_rate = 0.0
    if generated_items:
        valid_count = sum(1 for item in generated_items if item.get("validation_passed"))
        validation_pass_rate = valid_count / len(generated_items)

    return {
        "memory_profile": run_metadata.get("memory_profile"),
        "frame_selection": run_metadata.get("frame_selection"),
        "prompt_style": run_metadata.get("prompt_style"),
        "generation_profile": run_metadata.get("generation_profile"),
        "completion_rate": summary.get("completion_rate"),
        "oom_recovery_rate": summary.get("oom_recovery_rate"),
        "average_latency_sec": summary.get("average_latency_sec"),
        "average_output_words": summary.get("average_output_words"),
        "validation_pass_rate": round(validation_pass_rate, 4),
        "counts": summary.get("counts", {}),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare BDDX justification run summaries.")
    parser.add_argument("result_json", nargs="+", help="One or more result JSON files to summarize.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    for result_json in args.result_json:
        path = Path(result_json).resolve()
        summary = summarize_run(load_results(path))
        print(f"\n== {path.name} ==")
        for key, value in summary.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
