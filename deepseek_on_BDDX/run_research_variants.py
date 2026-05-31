import argparse
import shlex
import subprocess
from pathlib import Path
from typing import List


VARIANTS = [
    {
        "name": "baseline_compact_4f",
        "prompt_style": "compact",
        "target_frames": 4,
        "reasoning_mode": "none",
        "self_correct": False,
    },
    {
        "name": "improved_1f",
        "prompt_style": "improved",
        "target_frames": 1,
        "reasoning_mode": "none",
        "self_correct": True,
    },
    {
        "name": "improved_2f",
        "prompt_style": "improved",
        "target_frames": 2,
        "reasoning_mode": "none",
        "self_correct": True,
    },
    {
        "name": "improved_4f",
        "prompt_style": "improved",
        "target_frames": 4,
        "reasoning_mode": "none",
        "self_correct": True,
    },
    {
        "name": "improved_4f_no_self_correct",
        "prompt_style": "improved",
        "target_frames": 4,
        "reasoning_mode": "none",
        "self_correct": False,
    },
    {
        "name": "hidden_evidence_4f",
        "prompt_style": "improved",
        "target_frames": 4,
        "reasoning_mode": "hidden_evidence",
        "self_correct": True,
    },
]


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Print or execute the BDDX justification research-variant inference commands."
    )
    parser.add_argument(
        "--benchmark-json",
        default=str(script_dir / "benchmark_split.json"),
        help="Fixed benchmark split JSON shared by all variants.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(script_dir / "research_runs"),
        help="Directory where variant result JSON files are written.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional cap for smoke tests, e.g. 5.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run the commands. By default commands are printed only.",
    )
    parser.add_argument("--model-path", default="deepseek-ai/deepseek-vl-1.3b-chat")
    parser.add_argument("--memory-profile", choices=["quality", "balanced", "low_vram"], default="low_vram")
    parser.add_argument("--image-scale", type=float, default=0.5)
    parser.add_argument("--max-memory-gpu-gb", type=float, default=5.0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--oom-retry", action="store_true")
    return parser


def build_command(args: argparse.Namespace, variant: dict) -> List[str]:
    script_path = Path(__file__).resolve().parent / "run_justification_inference.py"
    output_path = Path(args.output_dir).resolve() / f"{variant['name']}.json"
    command = [
        "python",
        str(script_path),
        "--benchmark-json",
        str(Path(args.benchmark_json).resolve()),
        "--output-json",
        str(output_path),
        "--variant-name",
        variant["name"],
        "--model-path",
        args.model_path,
        "--memory-profile",
        args.memory_profile,
        "--image-scale",
        str(args.image_scale),
        "--max-memory-gpu-gb",
        str(args.max_memory_gpu_gb),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--frame-selection",
        "uniform",
        "--target-frames",
        str(variant["target_frames"]),
        "--prompt-style",
        variant["prompt_style"],
        "--reasoning-mode",
        variant["reasoning_mode"],
    ]
    if variant["self_correct"]:
        command.append("--self-correct")
    if args.oom_retry:
        command.append("--oom-retry")
    if args.max_videos is not None:
        command.extend(["--max-videos", str(args.max_videos)])
    return command


def main() -> None:
    args = build_arg_parser().parse_args()
    Path(args.output_dir).resolve().mkdir(parents=True, exist_ok=True)

    commands = [build_command(args, variant) for variant in VARIANTS]
    for command in commands:
        print(" ".join(shlex.quote(part) for part in command))

    if not args.execute:
        return

    for command in commands:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
