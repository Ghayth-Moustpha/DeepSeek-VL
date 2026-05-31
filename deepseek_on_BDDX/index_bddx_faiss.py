"""Build a FAISS index for BDD-X justifications using SentenceTransformers.

Usage:
  python index_bddx_faiss.py --dataset path/to/bddx_dataset.json --out-prefix deepseek_on_BDDX/bddx_dense_index

This script loads the processed dataset JSON (same format as other scripts in this repo),
extracts examples, embeds them and writes a FAISS index and metadata `.meta.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict

from dense_retriever import DenseRetriever


def load_dataset(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = []
    # Expect top-level dict of id -> entry or list of entries
    if isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
        for vid, entry in data.items():
            items.append({"id": vid, **entry})
    elif isinstance(data, list):
        for entry in data:
            vid = entry.get("id") or entry.get("video_id") or entry.get("video")
            items.append({"id": vid or str(len(items)), **entry})
    else:
        raise RuntimeError("Unsupported dataset JSON structure")
    return items


def curate_examples(items: List[Dict]) -> List[Dict]:
    examples = []
    for entry in items:
        action = entry.get("action", "").strip()
        justification = entry.get("justification", "").strip()
        frames = entry.get("frames", [])
        if not justification:
            continue
        ex = {
            "id": str(entry.get("id") or entry.get("video_id") or entry.get("video", "")),
            "action": action,
            "justification": justification,
            "frames": frames[:2],
        }
        examples.append(ex)
    return examples


def build_index(dataset_json: Path, out_prefix: Path, model_name: str = "all-MiniLM-L6-v2") -> None:
    print(f"Loading dataset from {dataset_json}")
    items = load_dataset(dataset_json)
    examples = curate_examples(items)
    print(f"Curated {len(examples)} examples for indexing")

    dr = DenseRetriever(model_name=model_name)
    dr.build(examples, embed_field="justification")
    dr.save(str(out_prefix))
    print(f"Saved FAISS index to {out_prefix}.index and metadata to {out_prefix}.meta.json")


def build_parser():
    p = argparse.ArgumentParser(description="Build FAISS+SBERT index for BDD-X justifications")
    p.add_argument("--dataset", required=True, help="Path to processed bddx_dataset.json")
    p.add_argument("--out-prefix", required=True, help="Output prefix for index/meta files")
    p.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformers model name")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    build_index(Path(args.dataset), Path(args.out_prefix), model_name=args.model)
