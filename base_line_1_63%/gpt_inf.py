import json
import csv
import re
import torch
import numpy as np
import time
from collections import defaultdict

from sentence_transformers import SentenceTransformer
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# =====================================================
# CONFIG
# =====================================================

model_path = "deepseek-ai/deepseek-vl-1.3b-chat"
num_videos_to_test = 16390
num_of_frames_to_use = 4

output_json = "results.json"
output_csv = "results.csv"

num_choices = 4
rag_top_k = 3

# =====================================================
# DATASET
# =====================================================

bddx_reader = BDDXFramesReader(
    "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"
)

all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"]
    })

bddx_reader = BDDXFramesReader(
    "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"
)

# =====================================================
# RETRIEVAL
# =====================================================

print("Building retrieval index...")

retrieval_model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

retrieval_corpus = [
    f"Action: {item['action']} Justification: {item['justification']}"
    for item in all_items
]

corpus_embeddings = retrieval_model.encode(
    retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Retrieval index ready.")


def retrieve_similar_examples(action, current_idx, k=3):

    query_embedding = retrieval_model.encode(
        action,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarities = corpus_embeddings @ query_embedding
    similarities[current_idx] = -1
    top_indices = similarities.argsort()[-k:][::-1]

    return [
        {
            "action": all_items[i]["action"],
            "justification": all_items[i]["justification"],
            "score": float(similarities[i])
        }
        for i in top_indices
    ]


# =====================================================
# MODEL
# =====================================================

vl_wrapper = DeepSeekVLWrapper(
    model_path=model_path,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,
    memory_profile="low_vram",
)

# =====================================================
# METRICS STORAGE (ADDED)
# =====================================================

results = []
latencies = []
correct_count = 0
confusion = defaultdict(lambda: defaultdict(int))

start_time = time.perf_counter()

# =====================================================
# LOOP
# =====================================================

for idx, (video_id, video_data) in enumerate(bddx_reader):

    if idx >= num_videos_to_test:
        break

    current_idx = next(
        (i for i, item in enumerate(all_items) if item["video_id"] == video_id),
        idx
    )

    frames = video_data["frames"][:num_of_frames_to_use]

    action = video_data["action"]
    correct_justification = video_data["justification"]

    all_justifications = [item["justification"] for item in all_items]

    wrong_justifications = np.random.choice(
        [j for j in all_justifications if j != correct_justification],
        size=num_choices - 1,
        replace=False
    ).tolist()

    options = [correct_justification] + wrong_justifications
    np.random.shuffle(options)

    correct_letter = chr(65 + options.index(correct_justification))

    retrieved_examples = retrieve_similar_examples(
        action,
        current_idx,
        rag_top_k
    )

    example_text = ""
    for i, ex in enumerate(retrieved_examples):
        example_text += f"""

Example {i+1}
Action:
{ex['action']}
Justification:
{ex['justification']}
"""

    placeholders = " ".join(["<image_placeholder>"] * len(frames))

    prompt = f"""
You are an autonomous driving reasoning expert.

Below are similar examples from the dataset:
{example_text}

Current Driver Action:
{action}

Driving Frames:
{placeholders}

Choose the most likely justification.

A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Answer ONLY A, B, C, or D.
"""

    conversation = [
        {"role": "User", "content": prompt, "images": frames},
        {"role": "Assistant", "content": ""}
    ]

    try:
        t0 = time.perf_counter()

        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )

        latency = time.perf_counter() - t0
        latencies.append(latency)

        raw_answer = payload["text"].strip()

        match = re.search(r"([ABCD])", raw_answer.upper())
        model_choice = match.group(1) if match else "UNKNOWN"

        is_correct = (model_choice == correct_letter)

        if is_correct:
            correct_count += 1

        confusion[correct_letter][model_choice] += 1

        results.append({
            "video_id": video_id,
            "gt": correct_letter,
            "pred": model_choice,
            "correct": is_correct,
            "latency": latency
        })

        print(f"[{idx+1}/{num_videos_to_test}] {video_id[:10]} | {model_choice} | {correct_letter} | {'✓' if is_correct else '✗'}")

    except Exception as e:
        print(f"Error: {e}")
        results.append({"video_id": video_id, "error": str(e)})

# =====================================================
# FINAL METRICS
# =====================================================

valid = [r for r in results if "correct" in r]
accuracy = correct_count / len(valid) if valid else 0

# latency stats
lat = np.array(latencies)
lat_mean = float(np.mean(lat)) if len(lat) else 0
lat_p95 = float(np.percentile(lat, 95)) if len(lat) else 0
lat_p99 = float(np.percentile(lat, 99)) if len(lat) else 0

# confusion matrix metrics
labels = ["A", "B", "C", "D"]

precision = {}
recall = {}
f1 = {}

for l in labels:
    tp = confusion[l][l]
    fp = sum(confusion[x][l] for x in labels if x != l)
    fn = sum(confusion[l][x] for x in labels if x != l)

    precision[l] = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall[l] = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1[l] = (
        2 * precision[l] * recall[l] / (precision[l] + recall[l])
        if (precision[l] + recall[l]) > 0 else 0
    )

macro_f1 = sum(f1.values()) / len(f1)

total_time = time.perf_counter() - start_time
throughput = len(valid) / total_time if total_time > 0 else 0

# =====================================================
# PRINT RESULTS
# =====================================================

print("\n================ FINAL RESULTS ================\n")
print(f"Accuracy     : {accuracy*100:.2f}%")
print(f"Latency mean : {lat_mean:.3f}s")
print(f"P95 latency  : {lat_p95:.3f}s")
print(f"P99 latency  : {lat_p99:.3f}s")
print(f"Macro F1     : {macro_f1:.3f}")
print(f"Throughput   : {throughput:.2f} samples/sec")

print("\nPer-class F1:")
for l in labels:
    print(f"{l}: P={precision[l]:.2f} R={recall[l]:.2f} F1={f1[l]:.2f}")

# =====================================================
# SAVE
# =====================================================

with open(output_json, "w") as f:
    json.dump(results, f, indent=2)

with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "gt", "pred", "correct", "latency"])
    for r in results:
        writer.writerow([r.get("video_id"), r.get("gt"), r.get("pred"), r.get("correct"), r.get("latency")])