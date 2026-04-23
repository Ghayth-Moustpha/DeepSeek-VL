import random
from typing import Dict, List, Optional


class JustificationPromptBuilder:
    """
    Builds short, grounded prompts for BDDX driving-justification inference.
    """

    def __init__(
        self,
        role: str = "expert autonomous driving analyst",
        prompt_style: str = "compact",
        reasoning_style: str = "short evidence statements",
        max_justification_words: int = 90,
        num_examples: int = 0,
    ):
        self.role = role
        self.prompt_style = prompt_style
        self.reasoning_style = reasoning_style
        self.max_justification_words = max_justification_words
        self.num_examples = num_examples
        self.examples_pool: List[Dict[str, str]] = []

    def set_examples_pool(self, dataset: Dict[str, Dict]) -> None:
        """
        Stores valid (action, justification) pairs for optional example retrieval.
        """
        self.examples_pool = [
            {
                "action": value["action"],
                "justification": value["justification"],
            }
            for value in dataset.values()
            if value.get("action") and value.get("justification")
        ]
        print(f"Few-shot pool ready: {len(self.examples_pool)} examples available.")

    def _get_examples(self, action: str) -> List[Dict[str, str]]:
        if self.num_examples <= 0 or not self.examples_pool:
            return []

        same_action = [example for example in self.examples_pool if example["action"] == action]
        if same_action:
            return same_action[: self.num_examples]

        if len(self.examples_pool) <= self.num_examples:
            return self.examples_pool
        return random.sample(self.examples_pool, self.num_examples)

    def build(self, action: str, num_frames: int) -> str:
        """
        Build the user prompt.
        - action: ground truth action (e.g., "The car is stopped")
        - num_frames: number of image placeholders to insert
        """
        image_tags = " ".join(["<image_placeholder>"] * num_frames)
        examples_text = ""

        if self.prompt_style == "compact_with_example":
            examples = self._get_examples(action)
            if examples:
                example = examples[0]
                examples_text = (
                    "Reference example from the same action class:\n"
                    f"Action: {example['action']}\n"
                    f"Justification: {example['justification']}\n\n"
                )

        prompt = (
            f'Explain briefly why the vehicle action is "{action}" based on these frames.\n'
            "Use only what is visible in the images.\n\n"
            f"{examples_text}"
            f"Action: {action}\n"
            f"Frames: {image_tags}\n"
            "Justification:"
        )
        return prompt
