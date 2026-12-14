import importlib.util
from typing import Dict, List, Optional

import torch
from deepseek_vl.models import VLChatProcessor
from deepseek_vl.utils.io import load_pil_images
from transformers import AutoModelForCausalLM

try:
    from PIL import Image
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except (ImportError, AttributeError):
    Image = None
    RESAMPLE_LANCZOS = None


class FTDeepSeekVLWrapper:
    """Wrapper for DeepSeek-VL model with low-VRAM inference controls and optional LoRA fine-tuning."""

    def __init__(
        self,
        model_path: str = "deepseek-ai/deepseek-vl-1.3b-chat",
        device_map: str = "auto",
        offload_folder: Optional[str] = None,
        offload_state_dict: bool = False,
        max_memory: Optional[Dict] = None,
        image_scale: float = 1.0,
        memory_profile: str = "low_vram",
        load_in_8bit: bool = False,
        lora_path: Optional[str] = None,         
    ):
        self.model_path = model_path
        self.device_map = device_map
        self.offload_folder = offload_folder
        self.offload_state_dict = offload_state_dict
        self.max_memory = max_memory
        self.image_scale = image_scale
        self.memory_profile = memory_profile
        self.load_in_8bit = load_in_8bit
        self.lora_path = lora_path                  # store for later
        self.processor = None
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _bitsandbytes_available(self) -> bool:
        return importlib.util.find_spec("bitsandbytes") is not None

    def _peft_available(self) -> bool:
        return importlib.util.find_spec("peft") is not None

    def _resize_pil_images(self, pil_images: List) -> List:
        """Optionally downscale loaded PIL images before processor encoding."""
        if self.image_scale == 1.0 or Image is None:
            return pil_images

        resized_images = []
        for image in pil_images:
            width, height = image.size
            resized_width = max(1, int(width * self.image_scale))
            resized_height = max(1, int(height * self.image_scale))
            resized_images.append(
                image.resize((resized_width, resized_height), RESAMPLE_LANCZOS)
            )
        return resized_images

    def _load_model(self) -> None:
        print(f"Loading DeepSeek-VL model from {self.model_path}...")
        self.processor = VLChatProcessor.from_pretrained(self.model_path)
        self.tokenizer = self.processor.tokenizer

        from_pretrained_kwargs = {
            "device_map": self.device_map,
            "trust_remote_code": True,
        }

        # Support bitsandbytes 8-bit loading when requested and available
        if self.load_in_8bit:
            if self._bitsandbytes_available():
                from_pretrained_kwargs["load_in_8bit"] = True
            else:
                print("Warning: bitsandbytes not available; falling back to non-8bit load.")

        if self.max_memory is not None:
            from_pretrained_kwargs["max_memory"] = self.max_memory
        else:
            # prefer fp16 when not using 8-bit
            if not from_pretrained_kwargs.get("load_in_8bit", False):
                from_pretrained_kwargs["torch_dtype"] = torch.float16

        if self.offload_folder:
            from_pretrained_kwargs["offload_folder"] = self.offload_folder
            from_pretrained_kwargs["offload_state_dict"] = self.offload_state_dict

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            **from_pretrained_kwargs,
        )

        # ------------------------------------------------------------
        # Apply LoRA adapters if a path is provided
        # ------------------------------------------------------------
        if self.lora_path is not None:
            if not self._peft_available():
                raise ImportError(
                    "PEFT library is required to load LoRA adapters. "
                    "Install it with: pip install peft"
                )
            from peft import PeftModel

            print(f"Loading LoRA adapters from {self.lora_path}...")
            # The language model is accessible as `self.model.language_model`
            # We apply LoRA to the language model only (as done during training)
            self.model.language_model = PeftModel.from_pretrained(
                self.model.language_model, self.lora_path
            )
            self.model.language_model.eval()
            print("LoRA adapters loaded successfully.")

        self.model.eval()
        print("Model loaded successfully.")

    def _cleanup_tensors(self, *objects) -> None:
        for obj in objects:
            if obj is not None:
                del obj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(
        self,
        conversation: List[Dict],
        max_new_tokens: int = 96,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.05,
        use_cache: bool = True,
    ) -> Dict[str, object]:
        """
        Generate a response from the model given a conversation.
        Returns both decoded text and light metadata for result logging.
        """
        pil_images = None
        prepare_inputs = None
        inputs_embeds = None
        outputs = None

        try:
            with torch.inference_mode():
                pil_images = load_pil_images(conversation)
                pil_images = self._resize_pil_images(pil_images)

                prepare_inputs = self.processor(
                    conversations=conversation,
                    images=pil_images,
                    force_batchify=True,
                ).to(self.model.device)

                prepare_inputs.pixel_values = prepare_inputs.pixel_values.to(self.model.dtype)
                inputs_embeds = self.model.prepare_inputs_embeds(**prepare_inputs)

                gen_kwargs = {
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": prepare_inputs.attention_mask,
                    "pad_token_id": self.tokenizer.eos_token_id,
                    "bos_token_id": self.tokenizer.bos_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "use_cache": use_cache,
                    "repetition_penalty": repetition_penalty,
                }
                if do_sample:
                    if temperature is not None:
                        gen_kwargs["temperature"] = temperature
                    if top_p is not None:
                        gen_kwargs["top_p"] = top_p

                outputs = self.model.language_model.generate(**gen_kwargs)

                answer = self.tokenizer.decode(
                    outputs[0].cpu().tolist(),
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                answer = answer.replace("Ġ", " ").replace("Ċ", "\n").strip()
                return {
                    "text": answer,
                    "generated_token_count": int(outputs.shape[-1]),
                }
        finally:
            self._cleanup_tensors(outputs, inputs_embeds, prepare_inputs, pil_images)

    def close(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()