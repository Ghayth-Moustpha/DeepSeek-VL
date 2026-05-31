import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import torch
from typer import prompt

from bddx_reader import BDDXFramesReader
from deepseek_wrapper import DeepSeekVLWrapper


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    processed_dir = script_dir / "BDDX_Processed"

    parser = argparse.ArgumentParser(description="Run captioning-only inference on BDDX frames.")
    parser.add_argument(
        "--dataset-json",
        default=str(processed_dir / "bddx_dataset.json"),
        help="Path to the processed BDDX dataset JSON.",
    )
    parser.add_argument(
        "--output-json",
        default=str(script_dir / "captioning_results.json"),
        help="Path to save generated caption results.",
    )
    parser.add_argument(
        "--model-path",
        default="deepseek-ai/deepseek-vl-1.3b-chat",
        help="Hugging Face model id or local path for DeepSeek-VL.",
    )
    parser.add_argument("--device-map", default="auto", help="Transformers device_map value.")
    parser.add_argument("--load-in-8bit", action="store_true", help="Prefer 8-bit loading.")
    parser.add_argument("--offload-folder", default=None, help="Optional offload folder.")
    parser.add_argument("--max-memory-gpu-gb", type=float, default=5.0)
    parser.add_argument("--image-scale", type=float, default=0.5)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--frame-selection", choices=["first_n", "uniform"], default="uniform")
    parser.add_argument("--target-frames", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--generation-profile", choices=["deterministic", "quality_pass"], default="deterministic")
    parser.add_argument("--save-conversation", action="store_true", help="Save raw conversation payload in results.")
    return parser


def build_max_memory_map(max_memory_gpu_gb: Optional[float]) -> Dict[object, str]:
    max_memory = {"cpu": "24GiB"}
    if max_memory_gpu_gb is not None and torch.cuda.is_available():
        max_memory[0] = f"{max_memory_gpu_gb:.0f}GiB"
    return max_memory


def select_frame_indices(total_frames: int, mode: str, target_frames: int) -> List[int]:
    if total_frames <= 0:
        return []
    frame_count = min(target_frames, total_frames)
    if mode == "first_n":
        return list(range(frame_count))
    if frame_count == 1:
        return [total_frames // 2]
    positions = [i / (frame_count - 1) for i in range(frame_count)]
    indices = [min(total_frames - 1, max(0, round((total_frames - 1) * p))) for p in positions]
    # dedupe while preserving order
    seen = set()
    uniq = []
    for i in indices:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    return uniq


def select_frames(all_frames: List[str], mode: str, target_frames: int) -> Tuple[List[str], List[int]]:
    indices = select_frame_indices(len(all_frames), mode, target_frames)
    return [all_frames[i] for i in indices], indices


def build_caption_prompt(num_frames: int, action: str) -> str:
    image_tags = " ".join(["<image_placeholder>"] * num_frames)
    return (
        "You are given a sequence of driving frames and a labeled vehicle action.\n"
        f"Action label: {action}\n\n"
        
        "Task:\n"
        "Generate ONE short justification explaining why this action is happening.\n\n"
        
        "Rules:\n"
        "- Base your answer ONLY on visible evidence in the frames.\n"
        "- Mention specific visual cues (cars, lanes, pedestrians, signals, etc.).\n"
        "- Keep it concise (1 sentence).\n\n"
        
        "Output format:\n"
        "because <visual reason>\n\n"
        
        f"Frames: {image_tags}\n"
        "Justification:"
    )


def build_wrapper(args: argparse.Namespace) -> DeepSeekVLWrapper:
    return DeepSeekVLWrapper(
        model_path=args.model_path,
        device_map=args.device_map,
        offload_folder=args.offload_folder,
        offload_state_dict=bool(args.offload_folder),
        max_memory=build_max_memory_map(args.max_memory_gpu_gb),
        image_scale=args.image_scale,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    dataset_json = Path(args.dataset_json).resolve()
    output_results_json = Path(args.output_json).resolve()
    reader = BDDXFramesReader(str(dataset_json))

    items = list(reader)
    if args.start_index:
        items = items[args.start_index:]
    if args.max_videos is not None:
        items = items[: args.max_videos]

    output_results_json.parent.mkdir(parents=True, exist_ok=True)

    wrapper = build_wrapper(args)
    results: Dict[str, Dict] = {}

    for sample_index, (video_id, entry) in enumerate(items, start=args.start_index):
        all_frames = entry.get("frames", [])
        if args.max_frames is not None:
            all_frames = all_frames[: args.max_frames]
        if not all_frames:
            print(f"Skipping {video_id}: no frames")
            continue

        selected_frames, selected_indices = select_frames(all_frames, args.frame_selection, args.target_frames)

        action = entry.get("action", "unknown")
        prompt = build_caption_prompt(len(selected_frames), action)
        conversation = [
            {"role": "User", "content": prompt, "images": selected_frames},
            {"role": "Assistant", "content": ""},
        ]

        start = time.perf_counter()
        payload = wrapper.generate(conversation=conversation, max_new_tokens=args.max_new_tokens)
        latency = time.perf_counter() - start

        caption = str(payload.get("text", "")).strip()

        results[video_id] = {
            "sample_index": sample_index,
            "frame_paths": selected_frames,
            "selected_frame_indices": selected_indices,
            "ground_truth_action": action,
            "ground_truth_justification": entry.get("justification", ""),
            "generated_caption": caption,
            "prompt_used": prompt,
            "latency_sec": round(latency, 4),
            "generated_tokens": int(payload.get("generated_token_count", 0)),
        }
        if args.save_conversation:
            results[video_id]["conversation"] = conversation
            results[video_id]["raw_payload"] = payload

        print(f"{video_id}: {caption}")

        with open(output_results_json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)

    wrapper.close()
    print(f"Captioning complete. Results saved to {output_results_json}")


if __name__ == "__main__":
    main()
