import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from bddx_reader import BDDXFramesReader
from deepseek_wrapper import DeepSeekVLWrapper
from evaluation_utils import ACTION_FAMILIES, normalize_action_family, preferred_prefix_for_action
from prompt_builder import JustificationPromptBuilder
from retrieval import Retriever
# Optional dense retriever (FAISS + SBERT)
try:
    from dense_retriever import DenseRetriever
except Exception:
    DenseRetriever = None
from retrieval_client import query_remote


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
        choices=["compact", "compact_with_example", "improved"],
        default="compact",
        help="Prompt template to use for justification generation.",
    )
    parser.add_argument(
        "--variant-name",
        default=None,
        help="Optional experiment label saved in run metadata for downstream evaluation.",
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
        default=300,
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
        default=1,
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
    parser.add_argument(
        "--reasoning-mode",
        choices=["none", "hidden_evidence"],
        default="none",
        help="Whether to run a hidden evidence pass before the final justification.",
    )
    parser.add_argument(
        "--reasoning-max-new-tokens",
        type=int,
        default=64,
        help="Maximum number of tokens for the hidden evidence pass.",
    )
    parser.add_argument(
        "--final-candidate-count",
        type=int,
        default=3,
        help="Number of final-answer candidates to score when reasoning is enabled.",
    )
    parser.add_argument(
        "--save-reasoning-trace",
        action="store_true",
        help="Save hidden evidence and candidate texts in the results JSON for debugging.",
    )
    parser.add_argument(
        "--use-retrieval",
        action="store_true",
        help="Enable retrieval-augmented prompting using a prebuilt TF-IDF index.",
    )
    parser.add_argument(
        "--retrieval-index",
        default=str(script_dir / "bddx_examples_index.joblib"),
        help="Path to the joblib index produced by index_bddx.py",
    )
    parser.add_argument(
        "--dense-retrieval",
        action="store_true",
        help="Use FAISS+SBERT dense retriever (requires built index).",
    )
    parser.add_argument(
        "--dense-index",
        default=str(script_dir / "bddx_dense_index"),
        help="Prefix path to FAISS dense index (writes/reads .index and .meta.json)",
    )
    parser.add_argument(
        "--retrieval-host",
        default=None,
        help="Optional HTTP host for a retriever service (e.g. http://localhost:8000).",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=1,
        help="Number of retrieved examples to include in the prompt.",
    )
    parser.add_argument(
        "--oracle-retrieval",
        action="store_true",
        help="Only include retrieved examples that exactly match the action label (diagnostic).",
    )
    parser.add_argument(
        "--rerank-by-similarity",
        action="store_true",
        help="Rerank generation candidates by TF-IDF similarity to retrieved justifications.",
    )
    parser.add_argument(
        "--auto-retry",
        action="store_true",
        default=True,
        help="Automatically retry once with a stricter prompt when output fails basic validation (fast).",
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
) -> Dict[str, object]:
    rng = random.Random(seed)
    family_to_items: Dict[str, List[str]] = {family: [] for family in ACTION_FAMILIES}
    for video_id, entry in items:
        family = normalize_action_family(entry.get("action", ""))
        family_to_items.setdefault(family, []).append(video_id)

    for family_ids in family_to_items.values():
        rng.shuffle(family_ids)

    total_items = sum(len(family_ids) for family_ids in family_to_items.values())
    sample_size = min(benchmark_size, total_items)
    quotas = {}
    remainders = []
    for family in ACTION_FAMILIES:
        exact = sample_size * len(family_to_items.get(family, [])) / max(1, total_items)
        quota = min(len(family_to_items.get(family, [])), int(exact))
        quotas[family] = quota
        remainders.append((exact - quota, family))

    remaining = sample_size - sum(quotas.values())
    for _, family in sorted(remainders, reverse=True):
        if remaining <= 0:
            break
        if quotas[family] < len(family_to_items.get(family, [])):
            quotas[family] += 1
            remaining -= 1

    benchmark_ids = []
    for family in ACTION_FAMILIES:
        benchmark_ids.extend(family_to_items.get(family, [])[: quotas.get(family, 0)])
    rng.shuffle(benchmark_ids)

    review_size = min(manual_review_size, len(benchmark_ids))
    manual_review_ids = benchmark_ids[:review_size]
    benchmark_family_counts = {family: 0 for family in ACTION_FAMILIES}
    manual_review_family_counts = {family: 0 for family in ACTION_FAMILIES}
    item_by_id = dict(items)
    for video_id in benchmark_ids:
        benchmark_family_counts[normalize_action_family(item_by_id[video_id].get("action", ""))] += 1
    for video_id in manual_review_ids:
        manual_review_family_counts[normalize_action_family(item_by_id[video_id].get("action", ""))] += 1

    return {
        "benchmark_ids": benchmark_ids,
        "manual_review_ids": manual_review_ids,
        "seed": seed,
        "stratified_by": "normalized_action_family",
        "benchmark_size": len(benchmark_ids),
        "manual_review_size": len(manual_review_ids),
        "action_families": ACTION_FAMILIES,
        "benchmark_family_counts": benchmark_family_counts,
        "manual_review_family_counts": manual_review_family_counts,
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


def build_run_metadata(
    args: argparse.Namespace,
    benchmark_spec: Optional[Dict[str, List[str]]],
    training_subset_path: Path,
) -> Dict[str, object]:
    return {
        "variant_name": args.variant_name,
        "memory_profile": args.memory_profile,
        "frame_selection": args.frame_selection,
        "target_frames": args.target_frames,
        "prompt_style": args.prompt_style,
        "generation_profile": args.generation_profile,
        "image_scale": args.image_scale,
        "reasoning_mode": args.reasoning_mode,
        "reasoning_max_new_tokens": args.reasoning_max_new_tokens,
        "final_candidate_count": args.final_candidate_count,
        "save_reasoning_trace": args.save_reasoning_trace,
        "benchmark_spec": benchmark_spec,
        "training_candidates_json": str(training_subset_path),
    }


def build_run_summary(metrics: Dict[str, float], total_items: int) -> Dict[str, object]:
    completed = metrics["ok"] + metrics["oom_recovered"]
    average_latency = metrics["total_latency_sec"] / max(1, completed)
    average_output_words = metrics["total_output_words"] / max(1, completed)
    return {
        "completion_rate": round(completed / max(1, total_items), 4),
        "oom_recovery_rate": round(metrics["oom_recovered"] / max(1, total_items), 4),
        "average_latency_sec": round(average_latency, 4),
        "average_output_words": round(average_output_words, 2),
        "counts": {
            "ok": metrics["ok"],
            "oom_recovered": metrics["oom_recovered"],
            "failed": metrics["failed"],
        },
    }


def is_cuda_oom(exc: Exception) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "cuda oom" in message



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


def normalize_generated_text(text: str, action: str) -> str:
    normalized = " ".join(text.strip().split())
    if not normalized:
        return normalized

    lower_text = normalized.lower()
    for label in ["justification:", "answer:", "reason:"]:
        if lower_text.startswith(label):
            normalized = normalized.split(":", 1)[1].strip()
            lower_text = normalized.lower()
            break

    return normalized


def simple_normalize_action(action: str) -> str:
    return re.sub(r"\W+", " ", (action or "").lower()).strip()


def candidate_similarity_to_retrieved(candidate: str, retrieved_texts: List[str]) -> float:
    """Compute average cosine similarity between candidate and retrieved_texts using TF-IDF."""
    if not retrieved_texts:
        return 0.0
    texts = list(retrieved_texts) + [candidate]
    try:
        vec = TfidfVectorizer().fit_transform(texts)
        # last vector is candidate
        cand_vec = vec[-1]
        others = vec[:-1]
        sims = (others @ cand_vec.T).toarray().ravel()
        # return average similarity
        return float(sims.mean()) if sims.size else 0.0
    except Exception:
        return 0.0


def should_self_correct(validation_errors: List[str]) -> bool:
    retryable_errors = {
        "caption_style",
        "boilerplate",
        "space_collapsed",
    }
    return any(error in retryable_errors for error in validation_errors)


def build_self_correction_prompt(
    action: str,
    previous_answer: str,
) -> str:
    return (
        f'The previous answer did not follow the task for the action "{action}".\n'
        "Rewrite it as one short visual reason from the frames.\n"
        "Avoid repeating the action or describing the whole scene.\n"
        "Return only the reason.\n\n"
        f"Previous answer: {previous_answer}\n"
        "Corrected reason:"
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


def build_evidence_generation_config(args: argparse.Namespace) -> Dict[str, object]:
    return {
        "max_new_tokens": args.reasoning_max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "repetition_penalty": 1.02,
        "use_cache": True,
    }


def build_candidate_generation_config(
    args: argparse.Namespace,
    candidate_index: int,
) -> Dict[str, object]:
    if candidate_index == 0:
        return {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "temperature": 0.3,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "use_cache": True,
        }
    temperature = min(0.35, 0.15 + 0.05 * candidate_index)
    return {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": 0.9,
        "repetition_penalty": 1.05,
        "use_cache": True,
    }


def normalize_evidence_text(text: str) -> str:
    lines = [line.strip(" -\t") for line in text.replace("\r", "\n").split("\n")]
    cleaned = [line for line in lines if line]
    if not cleaned:
        return ""
    return "\n".join(f"- {line}" for line in cleaned[:5])


def action_overlap_ratio(action: str, candidate_text: str) -> float:
    action_tokens = {
        token
        for token in re.findall(r"[a-z]+", action.lower())
        if token not in {"the", "a", "an", "is", "are", "to", "and", "of", "car", "vehicle"}
    }
    candidate_tokens = set(re.findall(r"[a-z]+", candidate_text.lower()))
    if not action_tokens:
        return 0.0
    return len(action_tokens & candidate_tokens) / len(action_tokens)


def score_candidate_text(
    text: str,
    action: str,
    max_justification_words: int,
) -> Tuple[int, List[str]]:
    valid, validation_errors = validate_output(text, max_justification_words)
    score = 0

    if valid:
        score += 100
    if "caption_style" in validation_errors:
        score -= 35
    if "too_long" in validation_errors:
        score -= 12
    if "boilerplate" in validation_errors:
        score -= 25
    if "corrupted_text" in validation_errors or "space_collapsed" in validation_errors:
        score -= 50
    if "empty" in validation_errors:
        score -= 80

    word_count = len(text.split())
    if 3 <= word_count <= 18:
        score += 10
    elif word_count <= 2:
        score -= 8
    else:
        score -= min(20, word_count - 18)

    overlap = action_overlap_ratio(action, text)
    if overlap >= 0.75:
        score -= 18
    elif overlap >= 0.5:
        score -= 10

    lower_text = text.lower()
    if "the image shows" in lower_text or "the car is" in lower_text:
        score -= 12
    if "," in text:
        score -= 2

    return score, validation_errors


def generate_reasoning_evidence(
    model_wrapper: DeepSeekVLWrapper,
    prompt_builder: JustificationPromptBuilder,
    args: argparse.Namespace,
    action: str,
    frames: List[str],
) -> Dict[str, object]:
    evidence_prompt = prompt_builder.build_evidence_prompt(action=action, num_frames=len(frames))
    conversation = [
        {
            "role": "User",
            "content": evidence_prompt,
            "images": frames,
        },
        {"role": "Assistant", "content": ""},
    ]
    evidence_payload = model_wrapper.generate(
        conversation=conversation,
        **build_evidence_generation_config(args),
    )
    evidence_text = normalize_evidence_text(evidence_payload["text"])
    return {
        "text": evidence_text,
        "prompt": evidence_prompt,
        "generated_token_count": evidence_payload["generated_token_count"],
    }


def generate_candidate_from_prompt(
    model_wrapper: DeepSeekVLWrapper,
    conversation: List[Dict],
    args: argparse.Namespace,
    action: str,
    candidate_index: int,
    generation_mode: str,
) -> Dict[str, object]:
    payload = model_wrapper.generate(
        conversation=conversation,
        **build_candidate_generation_config(args, candidate_index),
    )
    payload["raw_text"] = payload["text"]
    payload["text"] = normalize_generated_text(payload["text"], action)
    payload["text"] = trim_answer(payload["text"], args.max_justification_words + 10)
    payload["valid"], payload["validation_errors"] = validate_output(
        payload["text"],
        args.max_justification_words,
    )
    payload["generation_mode"] = generation_mode
    payload["self_corrected"] = False
    payload["self_correction_prompt"] = None
    payload["score"], _ = score_candidate_text(
        str(payload["text"]),
        action,
        args.max_justification_words,
    )
    return payload


def choose_best_candidate(candidates: List[Dict[str, object]]) -> Tuple[Dict[str, object], int]:
    ranked = sorted(
        enumerate(candidates),
        key=lambda item: (
            bool(item[1].get("valid")),
            int(item[1].get("score", -10**9)),
            -len(str(item[1].get("text", "")).split()),
            -item[0],
        ),
        reverse=True,
    )
    selected_index, selected = ranked[0]
    return selected, selected_index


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
        offload_folder=offload_folder,
        offload_state_dict=bool(offload_folder),
        max_memory=build_max_memory_map(args.max_memory_gpu_gb),
        image_scale=image_scale,
        memory_profile=args.memory_profile,
        load_in_8bit=bool(args.load_in_8bit),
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
    retriever: Optional[Retriever] = None,
    retrieval_host: Optional[str] = None,
) -> Dict[str, object]:
    evidence_trace = None
    evidence_prompt = None
    candidate_texts: List[str] = []
    candidate_scores: List[int] = []
    selected_candidate_index = 0

    if args.reasoning_mode == "hidden_evidence":
        evidence_trace = generate_reasoning_evidence(
            model_wrapper=model_wrapper,
            prompt_builder=prompt_builder,
            args=args,
            action=action,
            frames=frames,
        )
        evidence_prompt = evidence_trace["prompt"]
        evidence_text = evidence_trace["text"] or "- no clear visible evidence extracted"
        final_prompt = prompt_builder.build_final_from_evidence_prompt(
            action=action,
            evidence_text=evidence_text,
        )
    else:
        retrieved = []
        if args.use_retrieval:
            if retriever is not None:
                try:
                        raw_ret = retriever.query(action, top_k=args.retrieval_k)
                        # Normalize returned items to (id, metadata) tuples for downstream code
                        normalized = []
                        for item in raw_ret:
                            try:
                                if isinstance(item, (list, tuple)) and len(item) == 3:
                                    ex_id, ex_meta, score = item
                                    if isinstance(ex_meta, dict):
                                        normalized.append((ex_id, ex_meta))
                                    else:
                                        normalized.append((ex_id, {"justification": str(ex_meta)}))
                                elif isinstance(item, (list, tuple)) and len(item) == 2:
                                    ex_id, ex_meta = item
                                    normalized.append((ex_id, ex_meta))
                                else:
                                    # fallback: treat item as metadata with generated id
                                    normalized.append((str(item), {"justification": str(item)}))
                            except Exception:
                                continue
                        retrieved = normalized
                except Exception as exc:
                    print(f"Local retriever query failed: {exc}")
                    retrieved = []
            elif retrieval_host:
                try:
                    retrieved = query_remote(retrieval_host, action, top_k=args.retrieval_k)
                except Exception as exc:
                    print(f"Remote retriever query failed: {exc}")
                    retrieved = []

        # Oracle retrieval diagnostic: only keep retrieved items with matching normalized action
        if args.use_retrieval and retrieved and getattr(args, "oracle_retrieval", False):
            try:
                target_norm = simple_normalize_action(action)
                filtered = []
                for ex_id, ex in retrieved:
                    if simple_normalize_action(ex.get("action", "")) == target_norm:
                        filtered.append((ex_id, ex))
                if not filtered:
                    print("Oracle retrieval filter removed all retrieved examples; proceeding with original set.")
                else:
                    retrieved = filtered
            except Exception:
                pass

        # Debug: show retrieved examples (if any) and include them in the prompt
        if retrieved:
            try:
                print(f"Retrieved {len(retrieved)} examples for action '{action}':")
                for ex_id, ex in retrieved:
                    print(f" - {ex_id}: {ex.get('action','')} | {ex.get('justification','')}")
            except Exception:
                print("Retrieved examples (unprintable).")

        if args.use_retrieval and retrieved:
            final_prompt = prompt_builder.build_with_retrieved_examples(
                action=action, num_frames=len(frames), retrieved=retrieved
            )
        else:
            final_prompt = prompt_builder.build(action=action, num_frames=len(frames))

    conversation = [
        {
            "role": "User",
            "content": final_prompt,
            "images": frames,
        },
        {"role": "Assistant", "content": ""},
    ]

    if args.reasoning_mode == "none":
        candidate_count = 1
        if args.generation_profile == "quality_pass" and args.memory_profile == "quality":
            candidate_count = 2
    else:
        candidate_count = max(1, args.final_candidate_count)
    candidates = []
    for candidate_index in range(candidate_count):
        if args.reasoning_mode == "none":
            generation_mode = "deterministic" if candidate_index == 0 else "quality_pass"
        else:
            generation_mode = f"hidden_evidence_candidate_{candidate_index}"
        candidate = generate_candidate_from_prompt(
            model_wrapper=model_wrapper,
            conversation=conversation,
            args=args,
            action=action,
            candidate_index=candidate_index,
            generation_mode=generation_mode,
        )
        candidates.append(candidate)
        candidate_texts.append(str(candidate["text"]))
        candidate_scores.append(int(candidate["score"]))

    # Optionally rerank candidates by similarity to retrieved justifications (RAG-driver style)
    selected_candidate_index = 0
    if args.rerank_by_similarity and args.use_retrieval and retrieved:
        try:
            retrieved_texts = [ex.get("justification", "") for _, ex in retrieved]
            sim_scores = []
            for c in candidates:
                text = normalize_generated_text(str(c.get("text", "")), action)
                sim = candidate_similarity_to_retrieved(text, retrieved_texts)
                sim_scores.append(sim)
            # choose candidate with highest similarity
            if sim_scores:
                best_idx = int(max(range(len(sim_scores)), key=lambda i: sim_scores[i]))
                selected_candidate_index = best_idx
        except Exception:
            selected_candidate_index = 0
    chosen, _ = choose_best_candidate(candidates)
    # If reranked index differs, override chosen
    if selected_candidate_index is not None and selected_candidate_index != 0:
        try:
            chosen = candidates[selected_candidate_index]
        except Exception:
            pass
    chosen["initial_text"] = chosen["text"]

    if args.self_correct and not chosen["valid"] and should_self_correct(chosen["validation_errors"]):
        correction_conversation = [
            {
                "role": "User",
                "content": build_self_correction_prompt(action, chosen["text"]),
                "images": frames,
            },
            {"role": "Assistant", "content": ""},
        ]
        corrected = model_wrapper.generate(
            conversation=correction_conversation,
            **build_generation_config(args, retry_step=0),
        )
        corrected["raw_text"] = corrected["text"]
        corrected["text"] = normalize_generated_text(corrected["text"], action)
        corrected["text"] = trim_answer(corrected["text"], args.max_justification_words + 10)
        corrected["valid"], corrected["validation_errors"] = validate_output(
            corrected["text"],
            args.max_justification_words,
        )
        corrected["generation_mode"] = "self_corrected"
        corrected["self_corrected"] = True
        corrected["initial_text"] = chosen["initial_text"]
        corrected["self_correction_prompt"] = correction_conversation[0]["content"]
        corrected["score"], _ = score_candidate_text(
            str(corrected["text"]),
            action,
            args.max_justification_words,
        )
        corrected["space_collapsed"] = is_space_collapsed(corrected["text"])
        if not corrected["space_collapsed"] and (
            corrected["valid"] or int(corrected["score"]) >= int(chosen.get("score", -10**9))
        ):
            chosen = corrected

    # Lightweight auto-retry (fast path) when enabled and self-correct not explicitly requested
    if getattr(args, "auto_retry", False) and not args.self_correct and not chosen.get("valid", True):
        if should_self_correct(chosen.get("validation_errors", [])):
            try:
                retry_prompt = (
                    "Use only visible facts from the frames. Answer in one short sentence (<=12 words).\n"
                    + final_prompt
                )
                retry_conv = [
                    {"role": "User", "content": retry_prompt, "images": frames},
                    {"role": "Assistant", "content": ""},
                ]
                retry_gen = model_wrapper.generate(
                    conversation=retry_conv,
                    **build_generation_config(args, retry_step=1),
                )
                retry_gen["raw_text"] = retry_gen["text"]
                retry_gen["text"] = normalize_generated_text(retry_gen["text"], action)
                retry_gen["text"] = trim_answer(retry_gen["text"], args.max_justification_words + 10)
                retry_gen["valid"], retry_gen["validation_errors"] = validate_output(
                    retry_gen["text"], args.max_justification_words
                )
                retry_gen["generation_mode"] = "auto_retry"
                retry_gen["self_corrected"] = True
                retry_gen["self_correction_prompt"] = retry_prompt
                retry_gen["score"], _ = score_candidate_text(str(retry_gen["text"]), action, args.max_justification_words)
                retry_gen["space_collapsed"] = is_space_collapsed(retry_gen["text"])
                if retry_gen["valid"] and not retry_gen["space_collapsed"]:
                    chosen = retry_gen
            except Exception:
                pass

    chosen["prompt_used"] = final_prompt
    chosen["conversation"] = conversation
    chosen["reasoning_mode"] = args.reasoning_mode
    chosen["candidate_count"] = candidate_count
    chosen["selected_candidate_index"] = selected_candidate_index
    # Attach candidate metadata and full evidence payload (if any) to the chosen result.
    chosen["candidate_texts"] = candidate_texts
    chosen["candidate_scores"] = candidate_scores
    # full evidence dict contains keys: text, prompt, generated_token_count
    chosen["evidence"] = evidence_trace if evidence_trace is not None else None
    chosen["evidence_trace"] = evidence_trace["text"] if evidence_trace is not None else None
    chosen["evidence_prompt"] = evidence_prompt
    chosen["evidence_generated_token_count"] = (
        evidence_trace["generated_token_count"] if evidence_trace is not None else None
    )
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
    items, benchmark_spec = load_or_create_benchmark_subset(items, args)
    if args.start_index:
        items = items[args.start_index:]
    if args.max_videos is not None:
        items = items[:args.max_videos]
    output_results_json.parent.mkdir(parents=True, exist_ok=True)

    training_subset_path = output_results_json.with_name("bddx_justification_training_candidates.json")
    curate_training_candidates(items, training_subset_path)

    retriever = None
    if args.use_retrieval:
        if args.retrieval_host:
            print(f"Using remote retriever at {args.retrieval_host}")
        else:
            # Prefer dense retriever when requested
            if getattr(args, "dense_retrieval", False):
                if DenseRetriever is None:
                    print("DenseRetriever not available; install sentence-transformers and faiss-cpu to use --dense-retrieval")
                else:
                    try:
                        dr = DenseRetriever()
                        dr.load(str(args.dense_index))
                        retriever = dr
                        print(f"Loaded dense FAISS index from {args.dense_index}")
                    except Exception as exc:
                        print(f"Failed loading dense index: {exc}")
                        retriever = None
            else:
                retriever = Retriever()
                try:
                    retriever.load(Path(args.retrieval_index))
                    print(f"Loaded retrieval index from {args.retrieval_index}")
                except Exception as exc:
                    print(f"Failed loading retrieval index: {exc}")
                    retriever = None

    results = {}
    metrics = {
        "ok": 0,
        "oom_recovered": 0,
        "failed": 0,
        "total_latency_sec": 0.0,
        "total_output_words": 0,
    }
    results["_run_metadata"] = build_run_metadata(args, benchmark_spec, training_subset_path)
    results["_summary"] = build_run_summary(metrics, len(items))

    if not items:
        print("No samples selected for inference. Check --benchmark-json, --start-index, and --max-videos.")
        with open(output_results_json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
        print(f"\nInference complete. Results saved to {output_results_json}")
        return

    primary_wrapper = build_wrapper(args, image_scale=args.image_scale, stronger_offload=False)
    offload_wrapper = None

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
                    retriever=retriever,
                    retrieval_host=args.retrieval_host,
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
                "raw_generated_justification": payload.get("raw_text"),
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
                "reasoning_mode": payload.get("reasoning_mode", args.reasoning_mode),
                "candidate_count": payload.get("candidate_count", 1),
                "selected_candidate_index": payload.get("selected_candidate_index", 0),
            }
            if args.save_reasoning_trace:
                results[video_id]["candidate_texts"] = payload.get("candidate_texts")
                results[video_id]["candidate_scores"] = payload.get("candidate_scores")
                results[video_id]["evidence"] = payload.get("evidence")
                results[video_id]["evidence_trace"] = payload.get("evidence_trace")
                results[video_id]["evidence_prompt"] = payload.get("evidence_prompt")
                results[video_id]["evidence_generated_token_count"] = payload.get(
                    "evidence_generated_token_count"
                )

            metrics[success_payload["final_status"]] += 1
            metrics["total_latency_sec"] += success_payload["latency"]
            metrics["total_output_words"] += word_count

            print(f"\n=== {video_id} ({sample_index}) ===")
            print(f"Action: {gt_action}")
            print(f"Status: {success_payload['final_status']}")
            print(f"Generated:\n{generated_text}\n")

        results["_run_metadata"] = build_run_metadata(args, benchmark_spec, training_subset_path)
        results["_summary"] = build_run_summary(metrics, len(items))

        with open(output_results_json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)

    primary_wrapper.close()
    if offload_wrapper is not None:
        offload_wrapper.close()

    print(f"\nInference complete. Results saved to {output_results_json}")


if __name__ == "__main__":
    main()
