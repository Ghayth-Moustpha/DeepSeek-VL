"""Run retrieval vs baseline experiments on BDD-X using the existing inference script.

This script runs three variants:
 - zero_shot_minimal (no retrieval)
 - action_retrieval_1shot (use retrieval k=1)
 - action_retrieval_2shot (use retrieval k=2)

It calls `run_justification_inference.py` as a subprocess and then computes metrics.
"""
import argparse
import json
import subprocess
from pathlib import Path
from typing import List

from eval_metrics import compute_all
from bddx_reader import BDDXFramesReader


def run_variant(cmd: List[str], output_json: Path) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def collect_results(output_json: Path, dataset_json: Path):
    with open(output_json, "r", encoding="utf-8") as handle:
        results = json.load(handle)

    # skip metadata
    ids = [k for k in results.keys() if not k.startswith("_")]
    reader = BDDXFramesReader(str(dataset_json))
    hyps = []
    refs = []
    for vid in ids:
        entry = results.get(vid, {})
        hyp = entry.get("generated_justification", "")
        gt = entry.get("ground_truth_justification") or reader.data.get(vid, {}).get("justification", "")
        hyps.append(hyp)
        refs.append(gt)
    return hyps, refs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-json", default="deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--output-dir", default="./experiments")
    parser.add_argument("--retrieval-host", default=None, help="Optional retriever host, e.g. http://127.0.0.1:8000")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # add cautious memory flags for low-RAM setups
    base_cmd = [
        "python",
        "deepseek_on_BDDX/run_justification_inference.py",
        "--dataset-json",
        args.dataset_json,
        "--max-videos",
        str(args.samples),
        "--start-index",
        "0",
        "--memory-profile",
        "low_vram",
        "--oom-retry",
        "--target-frames",
        "2",
        "--image-scale",
        "0.5",
    ]

    variants = [
        ("zero_shot_minimal", base_cmd + ["--output-json", str(out_dir / "zero_shot.json")]),
        (
            "action_retrieval_1shot",
            base_cmd
            + [
                "--use-retrieval",
                "--retrieval-index",
                "deepseek_on_BDDX/bddx_examples_index.joblib",
                "--retrieval-k",
                "1",
                "--output-json",
                str(out_dir / "retrieval_1shot.json"),
            ],
        ),
        (
            "action_retrieval_2shot",
            base_cmd
            + [
                "--use-retrieval",
                "--retrieval-index",
                "deepseek_on_BDDX/bddx_examples_index.joblib",
                "--retrieval-k",
                "2",
                "--output-json",
                str(out_dir / "retrieval_2shot.json"),
            ],
        ),
    ]

    summary = {}
    for name, cmd in variants:
        # attach retrieval host if provided
        if args.retrieval_host:
            cmd += ["--retrieval-host", args.retrieval_host]

        out_path = Path(cmd[cmd.index("--output-json") + 1])
        run_variant(cmd, out_path)
        hyps, refs = collect_results(out_path, Path(args.dataset_json))
        metrics = compute_all(hyps, refs)
        summary[name] = metrics
        print(name, metrics)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("Experiments complete. Summary saved to", out_dir / "summary.json")


if __name__ == "__main__":
    main()
