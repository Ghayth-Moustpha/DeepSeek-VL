# prompt_builder.py
import random
from typing import List, Dict, Optional

class JustificationPromptBuilder:
    """
    Builds a prompt for the VL model to generate a justification for a given
    autonomous driving action, using optional few-shot examples from the dataset.
    """
    def __init__(self,
                 role: str = "expert autonomous driving analyst",
                 reasoning_style: str = "step_by_step",   # "step_by_step", "bullet_points", "paragraph"
                 max_length: str = "detailed but concise",
                 num_examples: int = 2):                  # number of real examples to include (0 = zero-shot)
        self.role = role
        self.reasoning_style = reasoning_style
        self.max_length = max_length
        self.num_examples = num_examples
        self.examples_pool: List[Dict[str, str]] = []     # list of {"action": ..., "justification": ...}

    def set_examples_pool(self, dataset: Dict[str, Dict]) -> None:
        """
        dataset: dict of {video_id: {"action": ..., "justification": ...}}
        Stores all valid (action, justification) pairs for few-shot selection.
        """
        self.examples_pool = [
            {"action": v["action"], "justification": v["justification"]}
            for v in dataset.values()
            if v.get("action") and v.get("justification")
        ]
        print(f"Few-shot pool ready: {len(self.examples_pool)} examples available.")

    def _get_random_examples(self, exclude_action: Optional[str] = None, k: Optional[int] = None) -> List[Dict[str, str]]:
        """Return k random examples, optionally excluding those with a specific action."""
        if k is None:
            k = self.num_examples
        pool = self.examples_pool
        if exclude_action is not None:
            pool = [ex for ex in pool if ex["action"] != exclude_action]
        if len(pool) < k:
            return pool   # return all available
        return random.sample(pool, k)

    def build(self, action: str, num_frames: int) -> str:
        """
        Build the user prompt.
        - action: ground truth action (e.g., "The car is stopped")
        - num_frames: number of image placeholders to insert
        """
        # Create image placeholders (one per frame)
        image_tags = " ".join(["<image_placeholder>"] * num_frames)

        # Base instruction
        instruction = f"""As an {self.role}, you are given a sequence of {num_frames} video frames showing a traffic scene from an autonomous vehicle's perspective. The vehicle performed the following action: "{action}".

Your task: Provide a {self.max_length} justification for why the vehicle took this action. Base your reasoning **only on visual evidence** visible in the frames (traffic lights, signs, road markings, pedestrians, other vehicles, obstacles, etc.). Follow traffic laws and common driving rules.

Please structure your answer as {self.reasoning_style.replace('_', ' ')}.
"""

        # Few-shot examples from the real dataset
        examples_text = ""
        if self.num_examples > 0 and self.examples_pool:
            # Exclude examples with the same action to avoid overfitting (optional)
            examples = self._get_random_examples(exclude_action=action, k=self.num_examples)
            if examples:
                examples_text = "\nHere are real examples from similar traffic scenes:\n\n"
                for i, ex in enumerate(examples, 1):
                    examples_text += f"Example {i}:\n"
                    examples_text += f"Action: {ex['action']}\n"
                    examples_text += f"Justification ({self.reasoning_style}):\n{ex['justification']}\n\n"

        # Combine everything
        prompt = f"{instruction}{examples_text}\nNow analyze the provided frames.\nAction: {action}\nFrames: {image_tags}\nJustification:"
        return prompt