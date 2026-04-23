import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from bddx_reader import BDDXFramesReader
from deepseek_wrapper import DeepSeekVLWrapper
from prompt_builder import JustificationPromptBuilder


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
        "--memory-profile",
        choices=["quality", "balanced", "low_vram"],
        default="low_vram",
        help="Inference profile tuned for available VRAM.",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Prefer 8-bit loading when bitsandbytes is available.",
    )
    parser.add_argument(
        "--offload-folder",
        default=None,
        help="Optional folder for CPU/disk offloading.",
    )
    parser.add_argument(
        "--max-memory-gpu-gb",
        type=float,
        default=5.0,
        help="GPU memory budget in GiB for transformers max_memory.",
    )
    parser.add_argument(
        "--oom-retry",
        action="store_true",
        help="Retry samples with a smaller configuration when CUDA OOM occurs.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["compact", "compact_with_example"],
        default="compact",
        help="Prompt template to use for justification generation.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=0,
        help="Number of optional retrieved examples to include in prompt construction.",
    )
    parser.add_argument(
        "--max-justification-words",
        type=int,
        default=90,
        help="Target upper bound for the justification output length.",
    )
    parser.add_argument(
        "--generation-profile",
        choices=["deterministic", "quality_pass"],
        default="deterministic",
        help="Generation strategy for decoding.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=96,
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
        help="Legacy cap on frames per video before frame selection.",
    )
    parser.add_argument(
        "--frame-selection",
        choices=["first_n", "uniform"],
        default="uniform",
        help="How to choose frames from the clip.",
    )
    parser.add_argument(
        "--target-frames",
        type=int,
        default=4,
        help="How many frames to use before OOM fallback.",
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
        help="Random seed for example sampling and benchmark generation.",
    )
    parser.add_argument(
        "--image-scale",
        type=float,
        default=None,
        help="Resize each frame before inference. Defaults by memory profile when omitted.",
    )
    parser.add_argument(
        "--benchmark-json",
        default=None,
        help="Optional JSON file describing a fixed benchmark subset to run.",
    )
    parser.add_argument(
        "--create-benchmark-json",
        default=None,
        help="Optional path to save a fixed benchmark split JSON before inference.",
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=50,
        help="Number of benchmark video ids to persist when creating a split.",
    )
    parser.add_argument(
        "--manual-review-size",
        type=int,
        default=20,
        help="Number of benchmark ids to flag for manual review.",
    )
    parser.add_argument(
        "--self-correct",
        action="store_true",
        help="Run one corrective retry when the first answer looks like captioning or misses the target format.",
    )
    return parser


def get_profile_defaults(memory_profile: str) -> Dict[str, object]:
    if memory_profile == "quality":
        return {
            "image_scale": 0.75,
            "target_frames": 4,
            "max_new_tokens": 96,
        }
    if memory_profile == "balanced":
        return {
            "image_scale": 0.5,
            "target_frames": 4,
            "max_new_tokens": 96,
        }
    return {
        "image_scale": 0.5,
        "target_frames": 4,
        "max_new_tokens": 96,
    }


def build_max_memory_map(max_memory_gpu_gb: Optional[float]) -> Dict[object, str]:
    max_memory = {"cpu": "24GiB"}
    if max_memory_gpu_gb is not None and torch.cuda.is_available():
        max_memory[0] = f"{max_memory_gpu_gb:.0f}GiB"
    return max_memory


def select_frame_indices(
    total_frames: int,
    mode: str,
    target_frames: int,
    fallback_level: int = 0,
) -> List[int]:
    if total_frames <= 0:
        return []

    if fallback_level >= 1:
        frame_count = min(2, total_frames)
        if frame_count == 1:
            return [0]
        positions = [0.25, 0.75][:frame_count]
    elif mode == "first_n":
        frame_count = min(target_frames, total_frames)
        return list(range(frame_count))
    else:
        frame_count = min(target_frames, total_frames)
        if frame_count == 1:
            positions = [0.5]
        else:
            positions = [i / (frame_count - 1) for i in range(frame_count)]
            positions = [0.10 + (0.90 - 0.10) * position for position in positions]

    indices = []
    for position in positions:
        index = min(total_frames - 1, max(0, round((total_frames - 1) * position)))
        if index not in indices:
            indices.append(index)

    if not indices:
        indices = [0]

    while len(indices) < frame_count:
        candidate = min(total_frames - 1, indices[-1] + 1)
        if candidate not in indices:
            indices.append(candidate)
        else:
            break
    return indices


def select_frames(
    all_frames: List[str],
    mode: str,
    target_frames: int,
    fallback_level: int = 0,
) -> Tuple[List[str], List[int]]:
    indices = select_frame_indices(len(all_frames), mode, target_frames, fallback_level)
    return [all_frames[index] for index in indices], indices


def build_benchmark_split(
    items: List[Tuple[str, Dict]],
    seed: int,
    benchmark_size: int,
    manual_review_size: int,
) -> Dict[str, List[str]]:
    rng = random.Random(seed)
    video_ids = [video_id for video_id, _ in items]
    sample_size = min(benchmark_size, len(video_ids))
    benchmark_ids = rng.sample(video_ids, sample_size) if sample_size < len(video_ids) else video_ids
    review_size = min(manual_review_size, len(benchmark_ids))
    manual_review_ids = benchmark_ids[:review_size]
    return {
        "benchmark_ids": benchmark_ids,
        "manual_review_ids": manual_review_ids,
    }


def load_or_create_benchmark_subset(
    items: List[Tuple[str, Dict]],
    args: argparse.Namespace,
) -> Tuple[List[Tuple[str, Dict]], Optional[Dict[str, List[str]]]]:
    benchmark_spec = None

    if args.create_benchmark_json:
        benchmark_spec = build_benchmark_split(
            items,
            seed=args.seed,
            benchmark_size=args.benchmark_size,
            manual_review_size=args.manual_review_size,
        )
        benchmark_path = Path(args.create_benchmark_json).resolve()
        benchmark_path.parent.mkdir(parents=True, exist_ok=True)
        with open(benchmark_path, "w", encoding="utf-8") as handle:
            json.dump(benchmark_spec, handle, indent=2, ensure_ascii=False)

    if args.benchmark_json:
        benchmark_path = Path(args.benchmark_json).resolve()
        with open(benchmark_path, "r", encoding="utf-8") as handle:
            benchmark_spec = json.load(handle)
        selected = set(benchmark_spec.get("benchmark_ids", []))
        items = [(video_id, entry) for video_id, entry in items if video_id in selected]

    return items, benchmark_spec


def is_cuda_oom(exc: Exception) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "cuda oom" in message


def preferred_prefix_for_action(action: str) -> str:
    lower_action = action.lower()
    goal_actions = [
        "turn",
        "merge",
        "enter",
        "continue",
        "move",
        "veer",
        "change lane",
        "pull",
    ]
    if any(token in lower_action for token in goal_actions):
        return "to"
    return "because"


def normalize_generated_text(text: str, action: str) -> str:
    normalized = text.strip()
    if not normalized:
        return normalized

    prefix = preferred_prefix_for_action(action)
    lower_text = normalized.lower()

    caption_openers = [
        "the image shows",
        "the image is",
        "this image",
        "the scene shows",
        "the scene is",
    ]
    if any(lower_text.startswith(opener) for opener in caption_openers):
        return normalized

    if lower_text.startswith("justification:"):
        normalized = normalized.split(":", 1)[1].strip()
        lower_text = normalized.lower()

    if lower_text.startswith("because") or lower_text.startswith("to "):
        return normalized

    return f"{prefix} {normalized}".strip()


def is_space_collapsed(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False

    words = stripped.split()
    if len(words) <= 2:
        # Catch cases like "because Theimagesshowsacardriving..."
        long_alpha_runs = re.findall(r"[A-Za-z]{18,}", stripped)
        return bool(long_alpha_runs)

    total_letters = sum(char.isalpha() for char in stripped)
    if total_letters < 20:
        return False

    long_alpha_runs = re.findall(r"[A-Za-z]{18,}", stripped)
    return bool(long_alpha_runs)


def validate_output(text: str, max_justification_words: int) -> Tuple[bool, List[str]]:
    reasons = []
    stripped = text.strip()

    if not stripped:
        reasons.append("empty")
    if len(stripped.split()) > max_justification_words + 20:
        reasons.append("too_long")

    lower_text = stripped.lower()
    boilerplate_markers = [
        "traffic laws and common driving rules",
        "cannot determine",
        "as an expert autonomous driving analyst",
    ]
    if any(marker in lower_text for marker in boilerplate_markers):
        reasons.append("boilerplate")

    if not (lower_text.startswith("because") or lower_text.startswith("to ")):
        reasons.append("missing_prefix")

    caption_openers = [
        "the image shows",
        "the image is",
        "this image",
        "the scene shows",
        "the scene is",
    ]
    if any(lower_text.startswith(opener) for opener in caption_openers):
        reasons.append("caption_style")

    corrupted_markers = ["ã", "æ", "ï¼", "Ģ", "Ĥ", "ä»"]
    if any(marker in stripped for marker in corrupted_markers):
        reasons.append("corrupted_text")
    if is_space_collapsed(stripped):
        reasons.append("space_collapsed")

    return len(reasons) == 0, reasons


def trim_answer(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def should_self_correct(validation_errors: List[str]) -> bool:
    retryable_errors = {
        "missing_prefix",
        "caption_style",
        "boilerplate",
        "space_collapsed",
    }
    return any(error in retryable_errors for error in validation_errors)


def build_self_correction_prompt(
    action: str,
    previous_answer: str,
) -> str:
    prefix = preferred_prefix_for_action(action)
    return (
        f'The previous answer did not follow the task for the action "{action}".\n'
        "Rewrite it as one short driving justification using only visible evidence from the frames.\n"
        "Do not describe the whole scene.\n"
        f'Start the answer with "{prefix}".\n'
        "Return only the corrected justification.\n\n"
        f"Previous answer: {previous_answer}\n"
        f"Corrected justification: {prefix}"
    )


def build_generation_config(args: argparse.Namespace, retry_step: int) -> Dict[str, object]:
    max_new_tokens = args.max_new_tokens
    if retry_step >= 2:
        max_new_tokens = min(max_new_tokens, 64)

    config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "repetition_penalty": 1.05,
        "use_cache": True,
    }
    return config


def maybe_run_quality_pass(
    model_wrapper: DeepSeekVLWrapper,
    conversation: List[Dict],
    args: argparse.Namespace,
    action: str,
) -> Optional[Dict[str, object]]:
    if args.generation_profile != "quality_pass" or args.memory_profile != "quality":
        return None

    sampled = model_wrapper.generate(
        conversation=conversation,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=0.2,
        top_p=0.9,
        repetition_penalty=1.05,
        use_cache=True,
    )
    sampled["text"] = normalize_generated_text(sampled["text"], action)
    sampled["text"] = trim_answer(sampled["text"], args.max_justification_words + 10)
    sampled["valid"], sampled["validation_errors"] = validate_output(
        sampled["text"],
        args.max_justification_words,
    )
    sampled["generation_mode"] = "quality_pass"
    return sampled


def choose_best_candidate(
    primary: Dict[str, object],
    alternate: Optional[Dict[str, object]],
) -> Dict[str, object]:
    if alternate is None:
        return primary
    if alternate.get("valid") and not primary.get("valid"):
        return alternate
    if alternate.get("valid") and primary.get("valid"):
        if len(str(alternate["text"]).split()) <= len(str(primary["text"]).split()):
            return alternate
    return primary


def build_wrapper(
    args: argparse.Namespace,
    image_scale: float,
    stronger_offload: bool = False,
) -> DeepSeekVLWrapper:
    offload_folder = args.offload_folder
    if stronger_offload and offload_folder is None:
        offload_folder = str((Path(__file__).resolve().parent / ".offload").resolve())

    return DeepSeekVLWrapper(
        model_path=args.model_path,
        device_map=args.device_map,
        load_in_8bit=args.load_in_8bit,
        offload_folder=offload_folder,
        offload_state_dict=bool(offload_folder),
        max_memory=build_max_memory_map(args.max_memory_gpu_gb),
        image_scale=image_scale,
        memory_profile=args.memory_profile,
    )


def curate_training_candidates(
    items: List[Tuple[str, Dict]],
    output_path: Path,
) -> None:
    curated = {}
    for video_id, entry in items:
        action = entry.get("action", "").strip()
        justification = entry.get("justification", "").strip()
        frames = entry.get("frames", [])
        if not action or not justification or len(justification.split()) > 40 or len(frames) < 2:
            continue
        curated[video_id] = {
            "action": action,
            "justification": justification,
            "frames": frames[:2],
        }

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(curated, handle, indent=2, ensure_ascii=False)


def run_inference_attempt(
    model_wrapper: DeepSeekVLWrapper,
    prompt_builder: JustificationPromptBuilder,
    args: argparse.Namespace,
    action: str,
    frames: List[str],
) -> Dict[str, object]:
    user_prompt = prompt_builder.build(action=action, num_frames=len(frames))
    conversation = [
        {
            "role": "User",
            "content": user_prompt,
            "images": frames,
        },
        {"role": "Assistant", "content": ""},
    ]

    primary = model_wrapper.generate(
        conversation=conversation,
        **build_generation_config(args, retry_step=0),
    )
    primary["text"] = normalize_generated_text(primary["text"], action)
    primary["text"] = trim_answer(primary["text"], args.max_justification_words + 10)
    primary["valid"], primary["validation_errors"] = validate_output(
        primary["text"],
        args.max_justification_words,
    )
    primary["generation_mode"] = "deterministic"
    primary["self_corrected"] = False
    primary["initial_text"] = primary["text"]

    if args.self_correct and not primary["valid"] and should_self_correct(primary["validation_errors"]):
        correction_conversation = [
            {
                "role": "User",
                "content": build_self_correction_prompt(action, primary["text"]),
                "images": frames,
            },
            {"role": "Assistant", "content": ""},
        ]
        corrected = model_wrapper.generate(
            conversation=correction_conversation,
            **build_generation_config(args, retry_step=0),
        )
        corrected["text"] = normalize_generated_text(corrected["text"], action)
        corrected["text"] = trim_answer(corrected["text"], args.max_justification_words + 10)
        corrected["valid"], corrected["validation_errors"] = validate_output(
            corrected["text"],
            args.max_justification_words,
        )
        corrected["generation_mode"] = "self_corrected"
        corrected["self_corrected"] = True
        corrected["initial_text"] = primary["initial_text"]
        corrected["self_correction_prompt"] = correction_conversation[0]["content"]
        corrected["space_collapsed"] = is_space_collapsed(corrected["text"])
        if not corrected["space_collapsed"] and (
            corrected["valid"] or len(corrected["validation_errors"]) <= len(primary["validation_errors"])
        ):
            primary = corrected

    alternate = maybe_run_quality_pass(model_wrapper, conversation, args, action)
    chosen = choose_best_candidate(primary, alternate)
    chosen["prompt_used"] = user_prompt
    chosen["conversation"] = conversation
    return chosen


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    defaults = get_profile_defaults(args.memory_profile)
    if args.image_scale is None:
        args.image_scale = float(defaults["image_scale"])
    if args.target_frames is None:
        args.target_frames = int(defaults["target_frames"])
    if args.max_new_tokens is None:
        args.max_new_tokens = int(defaults["max_new_tokens"])

    dataset_json = Path(args.dataset_json).resolve()
    output_results_json = Path(args.output_json).resolve()

    prompt_builder = JustificationPromptBuilder(
        role="expert autonomous driving analyst",
        prompt_style=args.prompt_style,
        reasoning_style="short evidence statements",
        max_justification_words=args.max_justification_words,
        num_examples=args.num_examples,
    )

    reader = BDDXFramesReader(str(dataset_json))
    if args.prompt_style == "compact_with_example" and args.num_examples > 0:
        prompt_builder.set_examples_pool(reader.data)

    items = list(reader)
    if args.start_index:
        items = items[args.start_index:]
    if args.max_videos is not None:
        items = items[:args.max_videos]

    items, benchmark_spec = load_or_create_benchmark_subset(items, args)
    output_results_json.parent.mkdir(parents=True, exist_ok=True)

    training_subset_path = output_results_json.with_name("bddx_justification_training_candidates.json")
    curate_training_candidates(items, training_subset_path)

    primary_wrapper = build_wrapper(args, image_scale=args.image_scale, stronger_offload=False)
    offload_wrapper = None
    results = {}
    metrics = {
        "ok": 0,
        "oom_recovered": 0,
        "failed": 0,
        "total_latency_sec": 0.0,
        "total_output_words": 0,
    }

    for sample_index, (video_id, entry) in enumerate(items, start=args.start_index):
        all_frames = entry.get("frames", [])
        if args.max_frames is not None:
            all_frames = all_frames[:args.max_frames]

        gt_action = entry.get("action", "")
        gt_justification = entry.get("justification", "")

        if not all_frames:
            print(f"Skipping {video_id}: no frames")
            continue
        if not gt_action:
            print(f"Skipping {video_id}: no action")
            continue

        missing_frames = [frame for frame in all_frames if not Path(frame).exists()]
        if missing_frames:
            print(f"Skipping {video_id}: {len(missing_frames)} missing frames")
            results[video_id] = {
                "sample_index": sample_index,
                "ground_truth_action": gt_action,
                "ground_truth_justification": gt_justification,
                "frame_paths": all_frames,
                "image_scale": args.image_scale,
                "memory_profile": args.memory_profile,
                "retry_count": 0,
                "final_status": "failed",
                "error": f"{len(missing_frames)} frame files were missing",
            }
            metrics["failed"] += 1
            continue

        attempt_specs = [
            {
                "fallback_level": 0,
                "image_scale": args.image_scale,
                "max_new_tokens": args.max_new_tokens,
                "stronger_offload": False,
            }
        ]
        if args.oom_retry:
            attempt_specs.extend(
                [
                    {
                        "fallback_level": 0,
                        "image_scale": 0.5,
                        "max_new_tokens": min(args.max_new_tokens, 96),
                        "stronger_offload": False,
                    },
                    {
                        "fallback_level": 1,
                        "image_scale": 0.5,
                        "max_new_tokens": min(args.max_new_tokens, 96),
                        "stronger_offload": False,
                    },
                    {
                        "fallback_level": 1,
                        "image_scale": 0.5,
                        "max_new_tokens": 64,
                        "stronger_offload": False,
                    },
                    {
                        "fallback_level": 1,
                        "image_scale": 0.5,
                        "max_new_tokens": 64,
                        "stronger_offload": True,
                    },
                ]
            )

        success_payload = None
        error_message = None
        retry_count = 0

        for attempt_index, attempt in enumerate(attempt_specs):
            selected_frames, selected_indices = select_frames(
                all_frames,
                mode=args.frame_selection,
                target_frames=args.target_frames,
                fallback_level=attempt["fallback_level"],
            )
            wrapper = primary_wrapper
            if attempt["stronger_offload"]:
                if offload_wrapper is None:
                    offload_wrapper = build_wrapper(
                        args,
                        image_scale=float(attempt["image_scale"]),
                        stronger_offload=True,
                    )
                else:
                    offload_wrapper.image_scale = float(attempt["image_scale"])
                wrapper = offload_wrapper
            else:
                wrapper.image_scale = float(attempt["image_scale"])

            local_args = argparse.Namespace(**vars(args))
            local_args.max_new_tokens = int(attempt["max_new_tokens"])

            start_time = time.perf_counter()
            try:
                payload = run_inference_attempt(
                    model_wrapper=wrapper,
                    prompt_builder=prompt_builder,
                    args=local_args,
                    action=gt_action,
                    frames=selected_frames,
                )
                latency = time.perf_counter() - start_time
                success_payload = {
                    "payload": payload,
                    "latency": latency,
                    "selected_frames": selected_frames,
                    "selected_indices": selected_indices,
                    "image_scale": attempt["image_scale"],
                    "retry_count": attempt_index,
                    "final_status": "oom_recovered" if attempt_index > 0 else "ok",
                    "stronger_offload": attempt["stronger_offload"],
                    "used_max_new_tokens": attempt["max_new_tokens"],
                }
                break
            except Exception as exc:
                latency = time.perf_counter() - start_time
                error_message = str(exc)
                retry_count = attempt_index
                if not (args.oom_retry and is_cuda_oom(exc) and attempt_index < len(attempt_specs) - 1):
                    print(f"Error on {video_id}: {exc}")
                    results[video_id] = {
                        "sample_index": sample_index,
                        "ground_truth_action": gt_action,
                        "ground_truth_justification": gt_justification,
                        "frame_paths": all_frames,
                        "selected_frame_indices": selected_indices,
                        "image_scale": attempt["image_scale"],
                        "memory_profile": args.memory_profile,
                        "retry_count": retry_count,
                        "final_status": "failed",
                        "latency_sec": round(latency, 4),
                        "error": error_message,
                    }
                    metrics["failed"] += 1
                    break

        if success_payload is not None:
            payload = success_payload["payload"]
            generated_text = str(payload["text"]).strip()
            word_count = len(generated_text.split())

            results[video_id] = {
                "sample_index": sample_index,
                "ground_truth_action": gt_action,
                "ground_truth_justification": gt_justification,
                "generated_justification": generated_text,
                "initial_generated_justification": payload.get("initial_text"),
                "prompt_used": payload["prompt_used"],
                "self_correction_prompt": payload.get("self_correction_prompt"),
                "num_frames": len(success_payload["selected_frames"]),
                "frame_paths": success_payload["selected_frames"],
                "selected_frame_indices": success_payload["selected_indices"],
                "image_scale": success_payload["image_scale"],
                "memory_profile": args.memory_profile,
                "retry_count": success_payload["retry_count"],
                "final_status": success_payload["final_status"],
                "latency_sec": round(success_payload["latency"], 4),
                "generation_tokens": payload["generated_token_count"],
                "output_word_count": word_count,
                "generation_mode": payload["generation_mode"],
                "self_corrected": payload.get("self_corrected", False),
                "validation_passed": payload["valid"],
                "validation_errors": payload["validation_errors"],
                "used_max_new_tokens": success_payload["used_max_new_tokens"],
                "stronger_offload": success_payload["stronger_offload"],
            }

            metrics[success_payload["final_status"]] += 1
            metrics["total_latency_sec"] += success_payload["latency"]
            metrics["total_output_words"] += word_count

            print(f"\n=== {video_id} ({sample_index}) ===")
            print(f"Action: {gt_action}")
            print(f"Status: {success_payload['final_status']}")
            print(f"Generated:\n{generated_text}\n")

        average_latency = (
            metrics["total_latency_sec"] / max(1, metrics["ok"] + metrics["oom_recovered"])
        )
        average_output_words = (
            metrics["total_output_words"] / max(1, metrics["ok"] + metrics["oom_recovered"])
        )
        results["_run_metadata"] = {
            "memory_profile": args.memory_profile,
            "frame_selection": args.frame_selection,
            "target_frames": args.target_frames,
            "prompt_style": args.prompt_style,
            "generation_profile": args.generation_profile,
            "image_scale": args.image_scale,
            "benchmark_spec": benchmark_spec,
            "training_candidates_json": str(training_subset_path),
        }
        results["_summary"] = {
            "completion_rate": round(
                (metrics["ok"] + metrics["oom_recovered"]) / max(1, len(items)),
                4,
            ),
            "oom_recovery_rate": round(metrics["oom_recovered"] / max(1, len(items)), 4),
            "average_latency_sec": round(average_latency, 4),
            "average_output_words": round(average_output_words, 2),
            "counts": {
                "ok": metrics["ok"],
                "oom_recovered": metrics["oom_recovered"],
                "failed": metrics["failed"],
            },
        }

        with open(output_results_json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)

    primary_wrapper.close()
    if offload_wrapper is not None:
        offload_wrapper.close()

    print(f"\nInference complete. Results saved to {output_results_json}")


if __name__ == "__main__":
    main()
