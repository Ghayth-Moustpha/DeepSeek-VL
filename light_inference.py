import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

CONFIG = {
    "model_path": "deepseek-ai/deepseek-vl-1.3b-chat",
    "train_split_ratio": 0.8,
    "random_seed": 42,
    "num_of_frames_to_use": 3,
    "rag_top_k": 2,
    "max_test_samples": 5,
    "max_new_tokens": 120,
    "output_dir": "benchmark_results",
    "output_json": "bddx_light_rag_openend.json",
    "output_csv": "bddx_light_rag_openend.csv",
    "image_scale": 1,
    "memory_profile": "low_vram",
    "retrieval_model_name": "sentence-transformers/all-mpnet-base-v2",
}

Path(CONFIG["output_dir"]).mkdir(parents=True, exist_ok=True)
random.seed(CONFIG["random_seed"])
np.random.seed(CONFIG["random_seed"])
torch.manual_seed(CONFIG["random_seed"])

print("Starting BDD-X Light-RAG Open-Ended Benchmark")
print(f"   Model: {CONFIG['model_path']}")
print(f"   Frames per video: {CONFIG['num_of_frames_to_use']}")
print(f"   Retrieval top-k: {CONFIG['rag_top_k']}")
print(f"   Train/Test split: {CONFIG['train_split_ratio']*100:.0f}% / {(1-CONFIG['train_split_ratio'])*100:.0f}%")

bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")
all_videos = list(bddx_reader)
video_ids = [vid for vid, _ in all_videos]
random.Random(CONFIG["random_seed"]).shuffle(video_ids)
split_idx = int(len(video_ids) * CONFIG["train_split_ratio"])
train_ids = set(video_ids[:split_idx])
test_ids = set(video_ids[split_idx:])
train_videos = [(vid, data) for vid, data in all_videos if vid in train_ids]
test_videos = [(vid, data) for vid, data in all_videos if vid in test_ids]

print(f"   Total videos: {len(video_ids)}")
print(f"   Training videos: {len(train_videos)}")
print(f"   Test videos: {len(test_videos)}")

if CONFIG["max_test_samples"] is not None and CONFIG["max_test_samples"] < len(test_videos):
    test_videos = test_videos[:CONFIG["max_test_samples"]]
    print(f"   Limited to first {CONFIG['max_test_samples']} test videos.")

print("\nBuilding Light-RAG memory from the training set...")
retrieval_model = SentenceTransformer(CONFIG["retrieval_model_name"])
train_actions = []
train_justifications = []
train_corpus = []
for _, data in train_videos:
    train_actions.append(data["action"])
    train_justifications.append(data["justification"])
    train_corpus.append(f"Action: {data['action']} | Justification: {data['justification']}")

corpus_embeddings = retrieval_model.encode(
    train_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=False,
)


def retrieve_similar_examples(action, k=CONFIG["rag_top_k"]):
    query_embedding = retrieval_model.encode(
        action,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    similarities = corpus_embeddings @ query_embedding
    top_indices = np.argsort(similarities)[-k:][::-1]
    return [
        {
            "action": train_actions[idx],
            "justification": train_justifications[idx],
            "score": float(similarities[idx]),
        }
        for idx in top_indices
    ]


def select_frames(frame_list, target_count):
    if not frame_list:
        return []
    if len(frame_list) <= target_count:
        return frame_list
    idxs = [0, len(frame_list) // 2, len(frame_list) - 1]
    selected = []
    for idx in idxs:
        if idx not in selected and 0 <= idx < len(frame_list):
            selected.append(idx)
    return [frame_list[i] for i in selected[:target_count]]

vl_wrapper = DeepSeekVLWrapper(
    model_path=CONFIG["model_path"],
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "6GB", "cpu": "16GB"},
    image_scale=CONFIG["image_scale"],
    memory_profile=CONFIG["memory_profile"],
)

rouge_scorer_obj = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
results = []

for idx, (video_id, video_data) in enumerate(tqdm(test_videos, desc="Evaluating preview set")):
    action = video_data["action"]
    gt_justification = video_data["justification"]
    selected_frames = select_frames(video_data["frames"], CONFIG["num_of_frames_to_use"])
    retrieved = retrieve_similar_examples(action, k=CONFIG["rag_top_k"])
    retrieved_text = " | ".join(
        [f"{ex['action']}: {ex['justification'][:80]}" for ex in retrieved]
    )
    placeholders = " ".join(["<image>"] * len(selected_frames))

    conversation = [
        {
            "role": "User",
            "content": f"""Why did the driver {action}? Keep it to 2 short sentences. Use the scene and relevant examples.

Examples: {retrieved_text}
Scene: {placeholders}
""",
            "images": selected_frames,
        },
        {"role": "Assistant", "content": ""},
    ]

    try:
        with torch.no_grad():
            payload = vl_wrapper.generate(
                conversation=conversation,
                max_new_tokens=CONFIG["max_new_tokens"],
                do_sample=False,
                temperature=0.0,
                use_cache=True,
            )
        model_justification = payload["text"].strip()
        rouge_scores = rouge_scorer_obj.score(gt_justification, model_justification)
        _, _, F1 = bert_score([model_justification], [gt_justification], lang="en", verbose=False)

        result = {
            "video_id": video_id,
            "action": action,
            "retrieved_examples": retrieved,
            "ground_truth_justification": gt_justification,
            "model_justification": model_justification,
            "metrics": {
                "rouge1_f": round(rouge_scores["rouge1"].fmeasure, 4),
                "rouge2_f": round(rouge_scores["rouge2"].fmeasure, 4),
                "rougeL_f": round(rouge_scores["rougeL"].fmeasure, 4),
                "bertscore_f1": round(F1.mean().item(), 4),
            },
        }
        results.append(result)

        if (idx + 1) % 1 == 0:
            print(f"[{idx+1:3d}/{len(test_videos)}] {video_id[:12]:12} | "
                  f"R-L: {result['metrics']['rougeL_f']:.3f} | "
                  f"BERT: {result['metrics']['bertscore_f1']:.3f}")
            print(f"   Model output: {model_justification[:160]}...")
    except Exception as e:
        print(f"Error on {video_id}: {e}")
        results.append({
            "video_id": video_id,
            "action": action,
            "error": str(e),
            "ground_truth_justification": gt_justification,
            "retrieved_examples": retrieved,
        })

    if torch.cuda.is_available() and (idx + 1) % 8 == 0:
        torch.cuda.empty_cache()

output_json_path = Path(CONFIG["output_dir"]) / CONFIG["output_json"]
output_csv_path = Path(CONFIG["output_dir"]) / CONFIG["output_csv"]
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "video_id", "action", "retrieved_examples", "model_justification",
        "ground_truth_justification", "rouge1_f", "rouge2_f", "rougeL_f", "bertscore_f1"
    ])
    for r in results:
        metrics = r.get("metrics", {})
        writer.writerow([
            r["video_id"],
            r.get("action", ""),
            json.dumps(r.get("retrieved_examples", []), ensure_ascii=False),
            r.get("model_justification", ""),
            r.get("ground_truth_justification", ""),
            metrics.get("rouge1_f", ""),
            metrics.get("rouge2_f", ""),
            metrics.get("rougeL_f", ""),
            metrics.get("bertscore_f1", "")
        ])

valid_results = [r for r in results if "metrics" in r]
if valid_results:
    avg_rougeL = sum(r["metrics"]["rougeL_f"] for r in valid_results) / len(valid_results)
    avg_bert = sum(r["metrics"]["bertscore_f1"] for r in valid_results) / len(valid_results)
    print("\n" + "=" * 70)
    print("LIGHT-RAG OPEN-ENDED PREVIEW SUMMARY")
    print("=" * 70)
    print(f"Total preview samples: {len(valid_results)}")
    print(f"Average ROUGE-L: {avg_rougeL:.4f}")
    print(f"Average BERTScore F1: {avg_bert:.4f}")
    print(f"Results saved to: {CONFIG['output_dir']}/")
    print("=" * 70)
else:
    print("\nNo valid preview results were generated.")

print("\nPreview completed. Full benchmark can run after this check.")
