"""Dense FAISS retriever powered by SentenceTransformers.

Provides a small API compatible with the existing TF-IDF `Retriever` used elsewhere:
- build(examples, embed_field='justification') -> builds in-memory FAISS index
- save(prefix_path) -> writes <prefix>.index and <prefix>.meta.json
- load(prefix_path) -> loads index + metadata
- query(text, top_k=5) -> returns list of (id, metadata_dict, score)

This implementation is intentionally minimal and CPU-friendly (faiss-cpu).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None  # lazy import error handled at runtime

try:
    import faiss
except Exception:
    faiss = None


class DenseRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.Index] = None
        self.id_map: List[str] = []
        self.metadata: Dict[str, Dict] = {}
        self.dim: Optional[int] = None

    def _ensure_model(self):
        if SentenceTransformer is None:
            raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def build(self, examples: List[Dict], embed_field: str = "justification", normalize: bool = True):
        """Build FAISS index from examples list. Each example is a dict with an `id` key.

        examples: list of dicts, each must contain 'id' and the `embed_field` text.
        """
        if faiss is None:
            raise ImportError("Please install faiss-cpu: pip install faiss-cpu")

        self._ensure_model()

        texts = [str(ex.get(embed_field, "")) for ex in examples]
        ids = [str(ex.get("id", f"ex_{i}")) for i, ex in enumerate(examples)]
        embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        if normalize:
            # normalize to unit length for cosine via inner-product
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embs = embs / norms

        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embs.astype(np.float32))

        self.index = index
        self.dim = dim
        self.id_map = ids
        self.metadata = {ex_id: ex for ex_id, ex in zip(ids, examples)}

    def save(self, prefix_path: str) -> None:
        p = Path(prefix_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            raise RuntimeError("Index not built")
        if faiss is None:
            raise ImportError("faiss-cpu not available")
        faiss.write_index(self.index, str(p.with_suffix(".index")))
        meta = {"id_map": self.id_map, "metadata": self.metadata, "model_name": self.model_name, "dim": self.dim}
        with open(p.with_suffix(".meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)

    def load(self, prefix_path: str) -> None:
        p = Path(prefix_path)
        if faiss is None:
            raise ImportError("faiss-cpu not available")
        self.index = faiss.read_index(str(p.with_suffix(".index")))
        with open(p.with_suffix(".meta.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        self.id_map = meta.get("id_map", [])
        self.metadata = meta.get("metadata", {})
        self.model_name = meta.get("model_name", self.model_name)
        self.dim = meta.get("dim", None)

    def query(self, text: str, top_k: int = 5) -> List[Tuple[str, Dict, float]]:
        """Return list of (id, metadata, score) sorted by score desc.

        Score is inner product (cosine if embeddings were normalized).
        """
        if self.index is None:
            raise RuntimeError("Index not loaded or built")
        self._ensure_model()
        q_emb = self.model.encode([str(text)], convert_to_numpy=True)
        # if index was built with normalized embs, normalize query
        if self.dim is not None and q_emb.shape[1] != self.dim:
            # try to adapt (rare)
            q_emb = q_emb[:, : self.dim]
        norms = np.linalg.norm(q_emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        q_emb = q_emb / norms
        D, I = self.index.search(q_emb.astype(np.float32), top_k)
        scores = D[0].tolist()
        indices = I[0].tolist()
        results = []
        for idx, score in zip(indices, scores):
            if idx < 0 or idx >= len(self.id_map):
                continue
            ex_id = self.id_map[idx]
            meta = self.metadata.get(ex_id, {})
            results.append((ex_id, meta, float(score)))
        return results


def quick_test_index_creation():
    # small smoke test helper not intended for production usage
    examples = [
        {"id": "1", "justification": "The car stopped because the light is red."},
        {"id": "2", "justification": "The vehicle slowed due to a pedestrian crossing."},
    ]
    dr = DenseRetriever()
    dr.build(examples)
    dr.save("/tmp/test_bddx_dense")


if __name__ == "__main__":
    quick_test_index_creation()
