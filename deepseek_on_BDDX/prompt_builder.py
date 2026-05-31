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

    def _build_examples_text(self, action: str) -> str:
        examples_text = ""
        if self.prompt_style in ("compact_with_example", "rag_driver"):
            examples = self._get_examples(action)
            if examples:
                # Use a single compact one-line example to mimic RAG-driver style
                example = examples[0]
                examples_text = f"Ex1 — Action: {example['action']}; Justif: {example['justification']}\n"
        return examples_text
    def build_with_retrieved_examples(self, action: str, num_frames: int, retrieved: list) -> str:
        """Build prompt text including externally retrieved examples.

        `retrieved` is a list of (example_id, {"action":..., "justification":...})
        """
        image_tags = self._build_image_tags(num_frames)
        examples_text = ""
        if retrieved:
            # produce compact one-line examples (RAG-driver style)
            parts = []
            for i, (ex_id, ex) in enumerate(retrieved, start=1):
                a = ex.get("action", "").replace("\n", " ")
                j = ex.get("justification", "").replace("\n", " ")
                parts.append(f"Ex{i} — Action: {a}; Justif: {j}")
            examples_text = "\n".join(parts) + "\n"

        if examples_text:
            return (
                f"{examples_text}"
                f"{image_tags}\n"
                "Write one concise factual justification (do not invent facts).\n"
                f"Why {action}? Answer:"
            )
        return f"{image_tags}\nWrite one concise factual justification (do not invent facts).\nWhy {action}? Answer:"
    
    def replace_car_with_ego(self, action: str) -> str:
        """Replace 'the car' with 'the ego car' (case‑sensitive, first occurrence)."""
        # If the string starts with "The car", insert "ego " after "The "
        if action.startswith("The car"):
            return action.replace("The car", "The ego car", 1)
        # Otherwise replace any 'the car'
        return action.replace("the car", "the ego car")

    def _build_image_tags(self, num_frames: int) -> str:
        image_tags = " ".join(["<image_placeholder>"] * num_frames)
        return image_tags

    def build(self, action: str, num_frames: int) -> str:
        image_tags = self._build_image_tags(num_frames)
        if self.prompt_style == "improved":
            return f"{image_tags}\nWhy {action}?"

        examples_text = self._build_examples_text(action)
        if examples_text:
            return (
                f"{examples_text}"
                f"{image_tags}\n"
                f"Why {action}? Answer:"
            )
        return f"{image_tags}\n Why {action}? Answer:"

    def build_evidence_prompt(self, action: str, num_frames: int) -> str:
        """
        Build a prompt for extracting short visual evidence before the final answer.
        """
        image_tags = self._build_image_tags(num_frames)
        return (
            f'Inspect the frames for the vehicle action "{action}".\n'
            "List 2 to 5 short evidence points using only visible facts from the frames.\n"
            "Keep each evidence point short and concrete.\n\n"
            f"Frames: {image_tags}\n"
            "Evidence:\n"
            "- "
        )

    def build_final_from_evidence_prompt(self, action: str, evidence_text: str) -> str:
        """
        Build a prompt for producing the final justification from a hidden evidence pass.
        """
        examples_text = self._build_examples_text(action)
        return (
            f'Use the evidence below to justify the vehicle action "{action}".\n'
            "Write exactly one short driving justification.\n"
            "Return only the final justification.\n\n"
            f"{examples_text}"
            f"Visible evidence:\n{evidence_text.strip()}\n\n"
            "Justification:"
        )
