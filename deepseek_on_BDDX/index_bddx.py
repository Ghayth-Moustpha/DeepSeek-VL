"""Build a TF-IDF index over BDD-X justifications for retrieval experiments.

Usage:
    python index_bddx.py --dataset-json path/to/bddx_dataset.json --output-index bddx_index.joblib
"""
import argparse
from pathlib import Path

from retrieval import Retriever, load_examples_from_json


def build_arg_parser():
    script_dir = Path(__file__).resolve().parent
    default_dataset = script_dir / "BDDX_Processed" / "bddx_dataset.json"
    parser = argparse.ArgumentParser(description="Build TF-IDF index for BDD-X examples")
    parser.add_argument("--dataset-json", default=str(default_dataset))
    parser.add_argument(
        "--output-index",
        default=str(script_dir / "bddx_examples_index.joblib"),
        help="Path to save the joblib index",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    dataset_json = Path(args.dataset_json)
    output_index = Path(args.output_index)

    if not dataset_json.exists():
        print(f"Dataset JSON not found: {dataset_json}")
        return

    examples = load_examples_from_json(dataset_json)
    print(f"Loaded {len(examples)} examples with action+justification.")

    retriever = Retriever()
    retriever.fit(examples)
    retriever.save(output_index)
    print(f"Saved index to {output_index}")


if __name__ == "__main__":
    main()
