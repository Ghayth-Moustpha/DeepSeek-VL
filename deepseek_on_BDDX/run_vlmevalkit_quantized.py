import argparse
import os
import runpy
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepseek_wrapper import DeepSeekVLWrapper


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Register the local quantized DeepSeek-VL model as a temporary "
            "VLMEvalKit model and launch VLMEvalKit evaluation."
        )
    )
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="VLMEvalKit dataset names, e.g. MME MMBench_DEV_EN SEEDBench_IMG.",
    )
    parser.add_argument(
        "--work-dir",
        default=str(REPO_ROOT / "vlmeval_outputs"),
        help="Directory where VLMEvalKit should write predictions and metrics.",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "infer"],
        default="all",
        help="Forwarded to VLMEvalKit run.py.",
    )
    parser.add_argument(
        "--model-name",
        default="DeepSeekVL_1p3B_Chat_8bit_Local",
        help="Temporary model key to register inside supported_VLM.",
    )
    parser.add_argument(
        "--model-path",
        default="deepseek-ai/deepseek-vl-1.3b-chat",
        help="Hugging Face model id or local path for DeepSeek-VL.",
    )
    parser.add_argument(
        "--precision",
        choices=["8bit", "fp16", "both"],
        default="both",
        help="Precision mode(s) to evaluate: 8bit, fp16 (float16), or both.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map value used when loading the model.",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Prefer 8-bit loading when bitsandbytes is available.",
    )
    parser.add_argument(
        "--offload-folder",
        default=None,
        help="Optional folder for CPU or disk offloading.",
    )
    parser.add_argument(
        "--max-memory-gpu-gb",
        type=float,
        default=5.0,
        help="GPU memory budget in GiB for transformers max_memory.",
    )
    parser.add_argument(
        "--image-scale",
        type=float,
        default=0.5,
        help="Resize each image before inference to save memory.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum number of generated tokens per VLMEvalKit sample.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.05,
        help="Repetition penalty passed to the underlying generator.",
    )
    parser.add_argument(
        "--vlmevalkit-path",
        default=None,
        help=(
            "Path to a VLMEvalKit checkout. If omitted, the script will try "
            "VLMEVALKIT_ROOT and installed package locations."
        ),
    )
    parser.add_argument(
        "--pythonpath-extra",
        nargs="*",
        default=[],
        help="Optional extra paths to prepend to sys.path before importing VLMEvalKit.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only validate setup and print the resolved VLMEvalKit run.py path.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Forward --verbose to VLMEvalKit.",
    )
    parser.add_argument(
        "vlmeval_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to VLMEvalKit after '--'.",
    )
    return parser


def build_max_memory_map(max_memory_gpu_gb: Optional[float]) -> Dict[object, str]:
    max_memory: Dict[object, str] = {"cpu": "24GiB"}
    if max_memory_gpu_gb is not None and torch.cuda.is_available():
        max_memory[0] = f"{max_memory_gpu_gb:.0f}GiB"
    return max_memory


def build_vlmeval_model_class():
    from vlmeval.vlm.base import BaseModel  # type: ignore

    class DeepSeekVLForVLMEval(BaseModel):
        INTERLEAVE = True

        def __init__(
            self,
            model_path: str,
            device_map: str = "auto",
            offload_folder: Optional[str] = None,
            max_memory_gpu_gb: Optional[float] = 5.0,
            image_scale: float = 0.5,
            max_new_tokens: int = 128,
            repetition_penalty: float = 1.05,
        ):
            self.wrapper = DeepSeekVLWrapper(
                model_path=model_path,
                device_map=device_map,
                offload_folder=offload_folder,
                offload_state_dict=bool(offload_folder),
                max_memory=build_max_memory_map(max_memory_gpu_gb),
                image_scale=image_scale,
            )
            self.max_new_tokens = max_new_tokens
            self.repetition_penalty = repetition_penalty

        def use_custom_prompt(self, dataset: str) -> bool:
            return False

        def build_prompt(self, line, dataset=None):
            raise NotImplementedError("This launcher uses VLMEvalKit dataset prompts.")

        def _message_to_conversation(self, message: List[Dict[str, str]]) -> List[Dict[str, object]]:
            prompt_parts: List[str] = []
            image_paths: List[str] = []

            for item in message:
                item_type = item["type"]
                value = str(item["value"])
                if item_type == "image":
                    prompt_parts.append("<image_placeholder>")
                    image_paths.append(value)
                elif item_type == "text":
                    prompt_parts.append(value)
                else:
                    raise ValueError(
                        f"Unsupported VLMEvalKit message type for DeepSeek-VL: {item_type}"
                    )

            prompt = "\n".join(part for part in prompt_parts if part.strip())
            return [
                {"role": "User", "content": prompt, "images": image_paths},
                {"role": "Assistant", "content": ""},
            ]

        def generate_inner(self, message, dataset=None):
            conversation = self._message_to_conversation(message)
            payload = self.wrapper.generate(
                conversation=conversation,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=self.repetition_penalty,
                use_cache=True,
            )
            return str(payload.get("text", "")).strip()

        def close(self) -> None:
            self.wrapper.close()

    return DeepSeekVLForVLMEval


def prepend_paths(paths: List[str]) -> None:
    for raw_path in reversed(paths):
        if not raw_path:
            continue
        resolved = str(Path(raw_path).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def candidate_vlmeval_roots(args: argparse.Namespace) -> List[Path]:
    candidates: List[Path] = []
    if args.vlmevalkit_path:
        candidates.append(Path(args.vlmevalkit_path).expanduser().resolve())

    env_root = os.environ.get("VLMEVALKIT_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())

    try:
        import vlmeval  # type: ignore

        package_root = Path(vlmeval.__file__).resolve().parent
        candidates.append(package_root.parent)
    except Exception:
        pass

    uniq: List[Path] = []
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        uniq.append(candidate)
    return uniq


def resolve_vlmeval_run_py(args: argparse.Namespace) -> Path:
    prepend_paths(args.pythonpath_extra)
    for root in candidate_vlmeval_roots(args):
        run_py = root / "run.py"
        if run_py.exists():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return run_py
    raise FileNotFoundError(
        "Could not locate VLMEvalKit run.py. Pass --vlmevalkit-path /path/to/VLMEvalKit "
        "or set VLMEVALKIT_ROOT."
    )


def register_model(args: argparse.Namespace) -> None:
    import vlmeval.vlm as vlm  # type: ignore
    from vlmeval.config import supported_VLM  # type: ignore

    model_class = build_vlmeval_model_class()
    vlm.DeepSeekVLForVLMEval = model_class
    supported_VLM[args.model_name] = partial(
        model_class,
        model_path=args.model_path,
        device_map=args.device_map,
        offload_folder=args.offload_folder,
        max_memory_gpu_gb=args.max_memory_gpu_gb,
        image_scale=args.image_scale,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
    )


def build_vlmeval_argv(args: argparse.Namespace) -> List[str]:
    forwarded = [
        "run.py",
        "--data",
        *args.data,
        "--model",
        args.model_name,
        "--work-dir",
        str(Path(args.work_dir).expanduser().resolve()),
        "--mode",
        args.mode,
    ]
    if args.verbose:
        forwarded.append("--verbose")

    extra = list(args.vlmeval_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    forwarded.extend(extra)
    return forwarded


def main() -> None:
    args = build_arg_parser().parse_args()
    run_py = resolve_vlmeval_run_py(args)

    print(f"Resolved VLMEvalKit run.py: {run_py}")
    print(f"Temporary VLMEvalKit model name: {args.model_name}")

    if args.check_only:
        return



if __name__ == "__main__":
    main()
