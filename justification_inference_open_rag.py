import json
import csv
import random
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
# ROUGE and BERTScore imports removed entirely

from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ================================================
# Configuration
# ================================================
CONFIG = {
    "model_path": "deepseek-ai/deepseek-vl-1.3b-chat",
    "random_seed": 42,
    "train_split_ratio": 0.8,
    "num_frames": 4,
    "max_new_tokens": 200,
    "rag_top_k": 1,
    "max_test_samples": 5,
    "output_json": "openend_rag_results.json",
    "output_csv": "openend_rag_results.csv",
    "image_scale": 1,
    "memory_profile": "low_vram",
    "retrieval_model_name": "sentence-transformers/all-mpnet-base-v2",
}

random.seed(CONFIG["random_seed"])
np.random.seed(CONFIG["random_seed"])
torch.manual_seed(CONFIG["random_seed"])

# ================================================
# Load dataset
# ================================================
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")
all_videos = list(bddx_reader)
video_ids = [vid for vid, _ in all_videos]
random.Random(CONFIG["random_seed"]).shuffle(video_ids)
split_idx = int(len(video_ids) * CONFIG["train_split_ratio"])
train_ids = set(video_ids[:split_idx])
test_ids  = set(video_ids[split_idx:])

print(f"Total videos: {len(video_ids)}")
print(f"Training videos: {len(train_ids)} (for retrieval index)")
print(f"Test videos: {len(test_ids)} (for evaluation)")

train_videos = [(vid, data) for vid, data in all_videos if vid in train_ids]
test_videos  = [(vid, data) for vid, data in all_videos if vid in test_ids]

if CONFIG["max_test_samples"] and CONFIG["max_test_samples"] < len(test_videos):
    test_videos = test_videos[:CONFIG["max_test_samples"]]

# ================================================
# Build retrieval index from TRAINING set only
# ================================================
print("Building retrieval index on training set...")
retrieval_model = SentenceTransformer(CONFIG["retrieval_model_name"])
train_corpus = []
train_actions = []
train_justifications = []
for vid, data in train_videos:
    action = data["action"]
    justification = data["justification"]
    train_actions.append(action)
    train_justifications.append(justification)
    train_corpus.append(f"Action: {action} Justification: {justification}")

corpus_embeddings = retrieval_model.encode(
    train_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)
print("Retrieval index ready.")

def retrieve_similar_examples(action, k=CONFIG["rag_top_k"]):
    query_embedding = retrieval_model.encode(
        action,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    similarities = corpus_embeddings @ query_embedding
    top_indices = np.argsort(similarities)[-k:][::-1]
    results = []
    for idx in top_indices:
        results.append({
            "action": train_actions[idx],
            "justification": train_justifications[idx],
            "score": float(similarities[idx])
        })
    return results

# ================================================
# Load the VL model
# ================================================
vl_wrapper = DeepSeekVLWrapper(
    model_path=CONFIG["model_path"],
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=CONFIG["image_scale"],
    memory_profile=CONFIG["memory_profile"],
)

# ================================================
# Generation loop (no metrics, just store)
# ================================================
results = []

for idx, (video_id, video_data) in enumerate(tqdm(test_videos, desc="Generating")):
    action = video_data["action"]
    gt_justification = video_data["justification"]

    # Sample frames
    frame_list = video_data["frames"]
    if len(frame_list) <= CONFIG["num_frames"]:
        frames = frame_list
    else:
        indices = np.linspace(0, len(frame_list)-1, CONFIG["num_frames"], dtype=int)
        frames = [frame_list[i] for i in indices]

    # Retrieve similar examples
    retrieved = retrieve_similar_examples(action, k=CONFIG["rag_top_k"])
    example_text = ""
    for i, ex in enumerate(retrieved):
        example_text += f"\nExample {i+1}:\n why {ex['action']}\n answer: {ex['justification']}\n"

    placeholders = " ".join(["<image_placeholder>"] * len(frames))
    prompt = f"""{example_text}
{placeholders}
Why {action}"""

    conversation = [
        {"role": "User", "content": prompt, "images": frames},
        {"role": "Assistant", "content": ""}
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
        generated = payload["text"].strip()

        # Print the result (as requested)
        print(f"\n{'='*60}")
        print(f"Video ID: {video_id}")
        print(f"Action: {action}")
        print(f"Ground Truth: {gt_justification}")
        print(f"Generated: {generated}")
        print(f"{'='*60}\n")

        # Store only the raw data (no metrics)
        result = {
            "video_id": video_id,
            "action": action,
            "ground_truth_justification": gt_justification,
            "generated_justification": generated,
            "prompt_used": prompt,
            "retrieved_examples": retrieved,
        }
        results.append(result)

    except Exception as e:
        print(f"❌ Error on {video_id}: {e}")
        results.append({
            "video_id": video_id,
            "error": str(e),
            "ground_truth_justification": gt_justification
        })

    if torch.cuda.is_available() and (idx+1) % 8 == 0:
        torch.cuda.empty_cache()

# ================================================
# Save results (no metrics columns)
# ================================================
with open(CONFIG["output_json"], "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(CONFIG["output_csv"], "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "ground_truth_justification",
                     "generated_justification", "prompt_used"])
    for r in results:
        if "error" not in r:
            writer.writerow([r["video_id"], r["action"],
                             r["ground_truth_justification"],
                             r["generated_justification"],
                             r["prompt_used"]])

print(f"\n📁 Results saved to {CONFIG['output_json']} and {CONFIG['output_csv']}")
print(f"Total samples generated: {len(results)}")