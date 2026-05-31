import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple


ACTION_FAMILIES = [
    "stopped",
    "slowing",
    "accelerating",
    "turning",
    "lane_veer",
    "forward_driving",
    "other",
]


def normalize_action_family(action: str) -> str:
    lower_action = action.lower()
    if any(token in lower_action for token in ["stop", "stopped", "parked", "not moving"]):
        return "stopped"
    if any(token in lower_action for token in ["slow", "brak", "deceler"]):
        return "slowing"
    if any(token in lower_action for token in ["accelerat", "speed up", "speeds up"]):
        return "accelerating"
    if any(token in lower_action for token in ["turn", "u-turn", "right hand", "left hand"]):
        return "turning"
    if any(token in lower_action for token in ["lane", "veer", "merge", "pull over"]):
        return "lane_veer"
    if any(token in lower_action for token in ["forward", "straight", "drive", "driving", "moves"]):
        return "forward_driving"
    return "other"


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


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def action_overlap_ratio(action: str, generated_text: str) -> float:
    action_tokens = {
        token
        for token in tokenize_text(action)
        if token not in {"the", "a", "an", "is", "are", "to", "and", "of", "car", "vehicle"}
    }
    generated_tokens = set(tokenize_text(generated_text))
    if not action_tokens:
        return 0.0
    return len(action_tokens & generated_tokens) / len(action_tokens)


def diagnostic_tags(
    action: str,
    generated_text: str,
    max_justification_words: int = 90,
) -> List[str]:
    tags = []
    stripped = generated_text.strip()
    lower_text = stripped.lower()

    if not stripped:
        tags.append("empty")
    if len(stripped.split()) > max_justification_words:
        tags.append("too_long")
    if any(
        lower_text.startswith(opener)
        for opener in [
            "the image shows",
            "the image is",
            "this image",
            "the scene shows",
            "the scene is",
        ]
    ):
        tags.append("caption_style")
    if action_overlap_ratio(action, stripped) >= 0.75:
        tags.append("action_copying")
    causal_markers = [
        "because",
        "since",
        "as ",
        "due to",
        "to ",
        "so ",
        "allowing",
        "indicating",
    ]
    if stripped and not any(lower_text.startswith(marker) or f" {marker}" in lower_text for marker in causal_markers):
        tags.append("no_causal_marker")
    return tags


def safe_mean(values: Iterable[float]) -> float:
    values = [value for value in values if value is not None]
    if not values:
        return 0.0
    return sum(values) / len(values)


def ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[index : index + n]) for index in range(max(0, len(tokens) - n + 1)))


def bleu_n(reference: str, candidate: str, n: int) -> float:
    reference_tokens = tokenize_text(reference)
    candidate_tokens = tokenize_text(candidate)
    if not reference_tokens or not candidate_tokens or len(candidate_tokens) < n:
        return 0.0

    reference_counts = ngram_counts(reference_tokens, n)
    candidate_counts = ngram_counts(candidate_tokens, n)
    overlap = sum(min(count, reference_counts[gram]) for gram, count in candidate_counts.items())
    total = sum(candidate_counts.values())
    if total == 0:
        return 0.0

    precision = overlap / total
    brevity_penalty = 1.0
    if len(candidate_tokens) < len(reference_tokens):
        brevity_penalty = math.exp(1 - len(reference_tokens) / max(1, len(candidate_tokens)))
    return brevity_penalty * precision


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    previous = [0] * (len(b) + 1)
    for left_token in a:
        current = [0]
        for index, right_token in enumerate(b, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(reference: str, candidate: str) -> float:
    reference_tokens = tokenize_text(reference)
    candidate_tokens = tokenize_text(candidate)
    if not reference_tokens or not candidate_tokens:
        return 0.0
    lcs = lcs_length(reference_tokens, candidate_tokens)
    precision = lcs / len(candidate_tokens)
    recall = lcs / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def serialize_list(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    return str(value)


def flatten_family_counts(items: Iterable[Tuple[str, str]]) -> Dict[str, int]:
    counts = {family: 0 for family in ACTION_FAMILIES}
    for _, action in items:
        counts[normalize_action_family(action)] += 1
    return counts
