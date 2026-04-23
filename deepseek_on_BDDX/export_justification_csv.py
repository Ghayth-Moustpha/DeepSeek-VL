import argparse
import csv
import json
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Export ground-truth and generated justifications to a CSV for evaluation."
    )
    parser.add_argument(
        "--input-json",
        default=str(script_dir / "justification_results.json"),
        help="Path to the justification results JSON.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(script_dir / "justification_eval.csv"),
        help="Path to save the evaluation CSV.",
    )
    return parser


def load_results(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_cell(value: object) -> str:
    if value is None:
        return ""
    # Keep one CSV row per sample by collapsing embedded newlines and extra spaces.
    return " ".join(str(value).split())


def export_csv(results: dict, output_path: Path) -> int:
    rows_written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["ground_truth_justification", "generated_justification"],
            quoting=csv.QUOTE_ALL,
            lineterminator="\n",
        )
        writer.writeheader()

        for key, value in results.items():
            if key.startswith("_") or not isinstance(value, dict):
                continue

            writer.writerow(
                {
                    "ground_truth_justification": normalize_cell(
                        value.get("ground_truth_justification", "")
                    ),
                    "generated_justification": normalize_cell(
                        value.get("generated_justification", "")
                    ),
                }
            )
            rows_written += 1

    return rows_written


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input_json).resolve()
    output_path = Path(args.output_csv).resolve()

    results = load_results(input_path)
    rows_written = export_csv(results, output_path)
    print(f"Wrote {rows_written} rows to {output_path}")


if __name__ == "__main__":
    main()
