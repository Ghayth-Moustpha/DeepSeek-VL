import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer


class Retriever:
    """Simple TF-IDF retriever over action+justification text for BDD-X examples."""

    def __init__(self) -> None:
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix: Optional[np.ndarray] = None
        self.ids: List[str] = []
        self.examples: Dict[str, Dict] = {}

    def fit(self, examples: Dict[str, Dict[str, str]]) -> None:
        """Fit TF-IDF on the provided examples.

        examples: mapping from example id -> {"action": str, "justification": str}
        """
        texts = []
        ids = []
        for ex_id, data in examples.items():
            action = (data.get("action") or "").strip()
            justification = (data.get("justification") or "").strip()
            combined = f"{action} {justification}".strip()
            texts.append(combined)
            ids.append(ex_id)

        if not texts:
            self.vectorizer = TfidfVectorizer()
            self.matrix = np.zeros((0, 0))
            self.ids = []
            self.examples = {}
            return

        self.vectorizer = TfidfVectorizer(max_features=16384, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(texts).astype(np.float32)
        self.ids = ids
        self.examples = examples

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        dump({
            "vectorizer": self.vectorizer,
            "matrix": self.matrix,
            "ids": self.ids,
            "examples": self.examples,
        }, str(path))

    def load(self, path: Path) -> None:
        data = load(str(path))
        self.vectorizer = data.get("vectorizer")
        self.matrix = data.get("matrix")
        self.ids = data.get("ids", [])
        self.examples = data.get("examples", {})

    def query(self, text: str, top_k: int = 2) -> List[Tuple[str, Dict[str, str]]]:
        """Return top_k (id, example) pairs most similar to the query text."""
        if self.vectorizer is None or self.matrix is None:
            return []

        q = self.vectorizer.transform([text]).astype(np.float32)
        # cosine similarity via dot product since TF-IDF rows are L2-normalized by default
        raw = (self.matrix @ q.T)
        # Ensure we return a 1-D numpy array of scores regardless of sparse/dense types
        try:
            scores = raw.toarray().ravel()
        except Exception:
            scores = np.asarray(raw).ravel()

        ranked = np.argsort(-scores)
        results: List[Tuple[str, Dict[str, str]]] = []
        for idx in ranked[:top_k]:
            try:
                ex_id = self.ids[int(idx)]
                results.append((ex_id, self.examples[ex_id]))
            except Exception:
                continue
        return results


def load_examples_from_json(dataset_json: Path) -> Dict[str, Dict[str, str]]:
    with open(dataset_json, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    # data expected to be mapping video_id -> entry
    examples = {}
    for vid, entry in data.items():
        action = (entry.get("action") or "").strip()
        justification = (entry.get("justification") or "").strip()
        if not action or not justification:
            continue
        examples[vid] = {"action": action, "justification": justification}
    return examples


__all__ = ["Retriever", "load_examples_from_json"]
