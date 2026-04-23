import argparse
import json
import random
from pathlib import Path

from prompt_builder import JustificationPromptBuilder
from bddx_reader import BDDXFramesReader
from deepseek_wrapper import DeepSeekVLWrapper


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    processed_dir = script_dir / "BDDX_Processed"

    parser = argparse.ArgumentParser(
        description="Run DeepSeek-VL justification inference on the processed BDDX dataset."
    )
    parser.add_argument(
        "--dataset-json",
        default=str(processed_dir / "bddx_dataset.json"),
        help="Path to the processed BDDX dataset JSON.",
    )
    parser.add_argument(
        "--output-json",
        default=str(script_dir / "justification_results.json"),
        help="Path to save generated results.",
    )
    parser.add_argument(
        "--model-path",
        default="deepseek-ai/deepseek-vl-1.3b-chat",
        help="Hugging Face model id or local path for DeepSeek-VL.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map value used when loading the model.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=2,
        help="Number of few-shot examples to include in each prompt.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=600,
        help="Maximum number of tokens to generate per sample.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional cap on the number of videos to process.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on frames per video. Uses the first N frames.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start index within the dataset iteration order.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for few-shot example sampling.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    dataset_json = Path(args.dataset_json).resolve()
    output_results_json = Path(args.output_json).resolve()

    prompt_builder = JustificationPromptBuilder(
        role="expert autonomous driving analyst",
        reasoning_style="step_by_step",
        max_length="detailed but concise",
        num_examples=args.num_examples,
    )

    reader = BDDXFramesReader(str(dataset_json))
    if prompt_builder.num_examples > 0:
        prompt_builder.set_examples_pool(reader.data)

    model_wrapper = DeepSeekVLWrapper(
        model_path=args.model_path,
        device_map=args.device_map,
    )

    items = list(reader)
    if args.start_index:
        items = items[args.start_index:]
    if args.max_videos is not None:
        items = items[:args.max_videos]

    output_results_json.parent.mkdir(parents=True, exist_ok=True)
    results = {}

    for sample_index, (video_id, entry) in enumerate(items, start=args.start_index):
        frames = entry.get("frames", [])
        if args.max_frames is not None:
            frames = frames[:args.max_frames]

        gt_action = entry.get("action", "")
        gt_justification = entry.get("justification", "")

        if not frames:
            print(f"Skipping {video_id}: no frames")
            continue
        if not gt_action:
            print(f"Skipping {video_id}: no action")
            continue

        missing_frames = [frame for frame in frames if not Path(frame).exists()]
        if missing_frames:
            print(f"Skipping {video_id}: {len(missing_frames)} missing frames")
            results[video_id] = {
                "ground_truth_action": gt_action,
                "ground_truth_justification": gt_justification,
                "error": f"{len(missing_frames)} frame files were missing",
            }
            continue

        user_prompt = prompt_builder.build(action=gt_action, num_frames=len(frames))
        conversation = [
            {
                "role": "User",
                "content": user_prompt,
                "images": frames,
            },
            {"role": "Assistant", "content": ""},
        ]

        try:
            generated = model_wrapper.generate(
                conversation,
                max_new_tokens=args.max_new_tokens,
            )

            results[video_id] = {
                "sample_index": sample_index,
                "ground_truth_action": gt_action,
                "ground_truth_justification": gt_justification,
                "generated_justification": generated,
                "prompt_used": user_prompt,
                "num_frames": len(frames),
            }
            print(f"\n=== {video_id} ({sample_index}) ===")
            print(f"Action: {gt_action}")
            print(f"GT Justification: {gt_justification}")
            print(f"Generated:\n{generated}\n")
        except Exception as exc:
            print(f"Error on {video_id}: {exc}")
            results[video_id] = {
                "sample_index": sample_index,
                "ground_truth_action": gt_action,
                "ground_truth_justification": gt_justification,
                "error": str(exc),
            }

        with open(output_results_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nInference complete. Results saved to {output_results_json}")


if __name__ == "__main__":
    main()
