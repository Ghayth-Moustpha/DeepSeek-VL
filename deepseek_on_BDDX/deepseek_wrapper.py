# deepseek_wrapper.py
import torch
from transformers import AutoModelForCausalLM
from deepseek_vl.models import VLChatProcessor
from deepseek_vl.utils.io import load_pil_images
from typing import List, Dict

class DeepSeekVLWrapper:
    """Wrapper for DeepSeek-VL model to simplify inference."""
    def __init__(self, model_path: str = "deepseek-ai/deepseek-vl-1.3b-chat", device_map: str = "auto"):
        self.model_path = model_path
        self.device_map = device_map
        self.processor = None
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        print(f"Loading DeepSeek-VL model from {self.model_path}...")
        self.processor = VLChatProcessor.from_pretrained(self.model_path)
        self.tokenizer = self.processor.tokenizer

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
            device_map=self.device_map,
            trust_remote_code=True
        )
        self.model.eval()
        print("Model loaded successfully.")

    def generate(self, conversation: List[Dict], max_new_tokens: int = 600) -> str:
        """
        Generate a response from the model given a conversation.
        conversation format: [
            {"role": "User", "content": "...", "images": ["path1.jpg", ...]},
            {"role": "Assistant", "content": ""}
        ]
        """
        # Load all images from the conversation
        pil_images = load_pil_images(conversation)

        # Prepare inputs
        prepare_inputs = self.processor(
            conversations=conversation,
            images=pil_images,
            force_batchify=True
        ).to(self.model.device)

        prepare_inputs.pixel_values = prepare_inputs.pixel_values.to(self.model.dtype)

        # Generate
        inputs_embeds = self.model.prepare_inputs_embeds(**prepare_inputs)
        outputs = self.model.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True
        )

        # Decode
        answer = self.tokenizer.decode(
            outputs[0].cpu().tolist(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        # Clean up special artifacts
        answer = answer.replace("Ġ", " ").replace("Ċ", "\n").strip()
        if answer.startswith("Justification:"):
            answer = answer[len("Justification:"):].strip()
        return answer