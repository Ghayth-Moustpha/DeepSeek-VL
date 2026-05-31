import json
import csv
import re
import torch
import numpy as np

from sentence_transformers import SentenceTransformer

from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper


# =====================================================
# Configuration
# =====================================================

model_path = "deepseek-ai/deepseek-vl-1.3b-chat"

num_videos_to_test = 50
num_of_frames_to_use = 4

output_json = "results.json"
output_csv = "results.csv"

num_choices = 4
rag_top_k = 3


# =====================================================
# Load Dataset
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
# Embedding Retrieval Index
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

    examples = []

    for idx in top_indices:
        examples.append({
            "action": all_items[idx]["action"],
            "justification": all_items[idx]["justification"],
            "score": float(similarities[idx])
        })

    return examples


# =====================================================
# Temporal Frame Sampling
# =====================================================

def sample_frames_temporally(frames, n_frames):

    if len(frames) <= n_frames:
        return frames

    indices = np.linspace(
        0,
        len(frames) - 1,
        n_frames,
        dtype=int
    )

    return [frames[i] for i in indices]


# =====================================================
# Load DeepSeek-VL
# =====================================================

vl_wrapper = DeepSeekVLWrapper(
    model_path=model_path,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={
        0: "5.6GB",
        "cpu": "16GB"
    },
    image_scale=1,
    memory_profile="low_vram", 
    
)

results = []
correct_count = 0


# =====================================================
# Evaluation Loop
# =====================================================

for idx, (video_id, video_data) in enumerate(bddx_reader):

    if idx >= num_videos_to_test:
        break

    current_idx = next(
        (
            i for i, item in enumerate(all_items)
            if item["video_id"] == video_id
        ),
        idx
    )

    frames = sample_frames_temporally(
        video_data["frames"],
        num_of_frames_to_use
    )

    action = video_data["action"]
    correct_justification = video_data["justification"]

    all_justifications = [
        item["justification"]
        for item in all_items
    ]

    wrong_justifications = np.random.choice(
        [j for j in all_justifications if j != correct_justification],
        size=num_choices - 1,
        replace=False
    ).tolist()

    options = [correct_justification] + wrong_justifications

    np.random.shuffle(options)

    correct_letter = chr(
        65 + options.index(correct_justification)
    )

    # =================================================
    # Retrieval
    # =================================================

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

    placeholders = " ".join(
        ["<image_placeholder>"] * len(frames)
    )

    # =================================================
    # Improved Prompt
    # =================================================

    prompt = f"""
You are an autonomous driving reasoning expert.

Below are similar examples from the dataset:

{example_text}

Current Driver Action:
{action}

Driving Frames:
{placeholders}

Analyze the scene carefully.

Choose the most likely justification.

Options:

A. {options[0]}

B. {options[1]}

C. {options[2]}

D. {options[3]}

Think step-by-step.

Finish with:

Answer: A

or

Answer: B

or

Answer: C

or

Answer: D
"""

    conversation = [
        {
            "role": "User",
            "content": prompt,
            "images": frames
        },
        {
            "role": "Assistant",
            "content": ""
        }
    ]

    try:

        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )

        raw_answer = payload["text"].strip()

        match = re.search(
            r"Answer:\s*([ABCD])",
            raw_answer,
            re.IGNORECASE
        )

        if match:
            model_choice = match.group(1).upper()
        else:

            letters = re.findall(
                r"\b([ABCD])\b",
                raw_answer.upper()
            )

            if letters:
                model_choice = letters[-1]
            else:
                model_choice = "UNKNOWN"

        is_correct = (
            model_choice == correct_letter
        )

        if is_correct:
            correct_count += 1

        results.append({
            "video_id": video_id,
            "action": action,
            "correct_letter": correct_letter,
            "model_answer": model_choice,
            "is_correct": is_correct,
            "ground_truth": correct_justification,
            "retrieved_examples": retrieved_examples,
            "raw_output": raw_answer
        })

        print(
            f"[{idx+1}/{num_videos_to_test}] "
            f"{video_id[:12]} "
            f"Pred={model_choice} "
            f"GT={correct_letter} "
            f"{'✓' if is_correct else '✗'}"
        )

    except Exception as e:

        print(
            f"Error processing {video_id}: {e}"
        )

        results.append({
            "video_id": video_id,
            "error": str(e)
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =====================================================
# Metrics
# =====================================================

accuracy = (
    correct_count / len(results) * 100
    if results else 0
)

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Videos       : {len(results)}")
print(f"Correct      : {correct_count}")
print(f"Accuracy     : {accuracy:.2f}%")
print(f"Random       : 25.00%")
print(f"Gain         : {accuracy - 25:.2f}%")

print("=" * 60)


# =====================================================
# Save JSON
# =====================================================

with open(
    output_json,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False
    )


# =====================================================
# Save CSV
# =====================================================

with open(
    output_csv,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "video_id",
        "model_answer",
        "correct_letter",
        "is_correct"
    ])

    for r in results:

        writer.writerow([
            r.get("video_id"),
            r.get("model_answer"),
            r.get("correct_letter"),
            r.get("is_correct")
        ])

print(f"\nSaved to {output_json}")
print(f"Saved to {output_csv}")