import json
import csv
import torch
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ------------------------------
# Configuration
# ------------------------------
model_path = "deepseek-ai/deepseek-vl-1.3b-chat"
num_videos_to_test = 50
num_of_frames_to_use = 4
output_json = "results.json"
output_csv = "results.csv"
num_choices = 4
rag_top_k = 1          # Number of retrieved examples to include (1 is enough)

# ------------------------------
# Load dataset
# ------------------------------
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

# Collect all items for retrieval index
all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"]
    })

# Reload a fresh reader for iteration (or reuse the list)
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

# Build TF‑IDF vectorizer on all actions (used for retrieval)
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
action_texts = [item["action"] for item in all_items]
tfidf_matrix = vectorizer.fit_transform(action_texts)

# Helper: retrieve top‑k similar actions (excluding current index)
def retrieve_similar_actions(current_action, current_idx, k=1):
    current_vec = vectorizer.transform([current_action])
    similarities = (tfidf_matrix @ current_vec.T).toarray().ravel()
    # Exclude current item
    similarities[current_idx] = -1.0
    top_indices = similarities.argsort()[-k:][::-1]
    return [(all_items[i]["action"], all_items[i]["justification"]) for i in top_indices if similarities[i] > 0]

# ------------------------------
# Load model
# ------------------------------
vl_wrapper = DeepSeekVLWrapper(
    model_path=model_path,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,
    memory_profile="low_vram",
)

results = []
correct_count = 0

# ------------------------------
# Main evaluation loop
# ------------------------------
for idx, (video_id, video_data) in enumerate(bddx_reader):
    if idx >= num_videos_to_test:
        break

    # Find current index in all_items (for exclusion)
    current_item_idx = next((i for i, item in enumerate(all_items) if item["video_id"] == video_id), idx)

    frames = random.sample(video_data["frames"], num_of_frames_to_use)
    action = video_data["action"]
    correct_justification = video_data["justification"]

    # Create multiple‑choice options (same as before)
    all_justifications = [item["justification"] for item in all_items]
    wrong_justifications = random.sample(
        [j for j in all_justifications if j != correct_justification],
        num_choices - 1
    )
    options = [correct_justification] + wrong_justifications
    random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_justification))

    # --- RAG: retrieve similar example ---
    retrieved = retrieve_similar_actions(action, current_item_idx, k=rag_top_k)
    example_text = ""
    if retrieved:
        ex_action, ex_just = retrieved[0]
        example_text = f"\nExample:\nAction: {ex_action}\nJustification: {ex_just}\n"

    placeholders = " ".join(["<image_placeholder>"] * len(frames))

    # Build prompt with the retrieved example
    prompt = f"""
{example_text}
The driver performed this action: {action}

Choose the most accurate justification based on what you see {placeholders} :

A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Reply with only the letter (A, B, C or D)."""

    conversation = [
        {"role": "User", "content": prompt, "images": frames},
        {"role": "Assistant", "content": ""},
    ]

    try:
        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=8,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
        )
        raw_answer = payload["text"].strip()
        answer = raw_answer.upper()
        if 'A' in answer:
            model_choice = 'A'
        elif 'B' in answer:
            model_choice = 'B'
        elif 'C' in answer:
            model_choice = 'C'
        elif 'D' in answer:
            model_choice = 'D'
        else:
            model_choice = raw_answer[:1].upper()

        is_correct = model_choice == correct_letter
        if is_correct:
            correct_count += 1

        results.append({
            "video_id": video_id,
            "ground_truth_action": action,
            "ground_truth_justification": correct_justification,
            "model_answer": model_choice,
            "correct_letter": correct_letter,
            "is_correct": is_correct,
            "raw_output": raw_answer,
            "retrieved_example": retrieved[0][1] if retrieved else None,
            "options": options
        })

        print(f"✅ [{idx+1:2d}/{num_videos_to_test}] {video_id[:12]:12} | "
              f"Model: {model_choice} | Correct: {correct_letter} | {'✓' if is_correct else '✗'}")

    except Exception as e:
        print(f"❌ Error on {video_id}: {e}")
        results.append({"video_id": video_id, "error": str(e)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ------------------------------
# Final Evaluation Metrics
# ------------------------------
accuracy = (correct_count / len(results) * 100) if results else 0
print("\n" + "="*60)
print("🎯 FINAL EVALUATION RESULTS (with RAG)")
print("="*60)
print(f"Total videos evaluated : {len(results)}")
print(f"Correct predictions    : {correct_count}")
print(f"Accuracy               : {accuracy:.2f}%")
print(f"Random baseline        : 25.00%")
print(f"Improvement over random: {accuracy - 25:.2f}%")
print("="*60)

with open(output_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "model_answer", "correct_letter",
                     "is_correct", "ground_truth_justification", "retrieved_example"])
    for r in results:
        writer.writerow([
            r.get("video_id", ""),
            r.get("ground_truth_action", ""),
            r.get("model_answer", ""),
            r.get("correct_letter", ""),
            r.get("is_correct", False),
            r.get("ground_truth_justification", ""),
            r.get("retrieved_example", "")
        ])

print(f"\n📁 Results saved to {output_json} and {output_csv}")
print("🎉 Benchmark completed with RAG!")