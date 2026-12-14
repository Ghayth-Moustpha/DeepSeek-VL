import json
import csv
import torch
import random
import time
import numpy as np
from collections import Counter, defaultdict
from torch.utils.data import DataLoader, Subset
from sentence_transformers import SentenceTransformer
from peft import PeftModel
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper
from bddx_mcq import BDDXMCQDataset

# =====================================================
# CONFIGURATION
# =====================================================
BASE_MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
LORA_ADAPTER_PATH = "./deepseek_lora_finetuned"
DATA_DIR = "dataset/bdd_x_mcq"
NUM_TEST_SAMPLES = None       
RAG_TOP_K = 3
FRAMES_PER_VIDEO = 4
NUM_WORKERS = 0
OUTPUT_JSON = "results_voting_lora.json"
OUTPUT_CSV = "results_voting_lora.csv"
OUTPUT_METRICS = "metrics_voting_lora.json"
SEED = 42

FRAME_PAIRS = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]

random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# =====================================================
# 1. LOAD WRAPPER AND INJECT LoRA ADAPTERS
# =====================================================
print("=" * 80)
print("🤖 LOADING DeepSeekVLWrapper + FINE‑TUNED LoRA")
print("=" * 80)

# Use the same wrapper as in your original evaluation
wrapper = DeepSeekVLWrapper(
    model_path=BASE_MODEL_PATH,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,
    memory_profile="low_vram",
)

# Load LoRA adapters onto the language_model inside the wrapper
wrapper.model.language_model = PeftModel.from_pretrained(
    wrapper.model.language_model,
    LORA_ADAPTER_PATH
)
wrapper.model.eval()
torch.cuda.empty_cache()
print("✅ LoRA adapters loaded. Wrapper ready for generation.\n")

# =====================================================
# 2. LOAD DATASET AND SPLIT TRAIN / TEST
# =====================================================
print("📂 Loading BDD-X MCQ dataset...")
full_dataset = BDDXMCQDataset(data_dir=DATA_DIR)
print(f"Total samples: {len(full_dataset)}")

indices = list(range(len(full_dataset)))
random.shuffle(indices)
split = int(0.8 * len(indices))
train_indices = indices[:split]
test_indices = indices[split:]

if NUM_TEST_SAMPLES and NUM_TEST_SAMPLES < len(test_indices):
    test_indices = random.sample(test_indices, NUM_TEST_SAMPLES)

train_dataset = Subset(full_dataset, train_indices)
test_dataset = Subset(full_dataset, test_indices)
print(f"Split: {len(train_dataset)} training, {len(test_dataset)} testing")

# =====================================================
# 3. BUILD RAG INDEX FROM TRAIN SET
# =====================================================
print("\n🔍 Building RAG index...")
train_items = []
train_id_to_idx = {}
for idx, sample in enumerate(train_dataset):
    video_id = sample["video_id"]
    action = sample["action"]
    correct_idx = sample["correct_index"]
    justification = sample["options"][correct_idx]
    train_items.append({"action": action, "justification": justification})
    train_id_to_idx[video_id] = idx

retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
if torch.cuda.is_available():
    retrieval_model = retrieval_model.to("cuda")

train_actions = [item["action"] for item in train_items]
corpus_embeddings = retrieval_model.encode(
    train_actions,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)
print("RAG index ready.\n")

# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================
def retrieve_similar_examples(action, current_video_id, k=RAG_TOP_K):
    query = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
    sim = corpus_embeddings @ query
    if current_video_id in train_id_to_idx:
        sim[train_id_to_idx[current_video_id]] = -1
    top_indices = sim.argsort()[-k:][::-1]
    return [{"action": train_items[i]["action"],
             "justification": train_items[i]["justification"],
             "score": float(sim[i])} for i in top_indices]

def sample_frames(frames, n):
    if len(frames) <= n:
        return frames
    indices = np.linspace(0, len(frames)-1, n, dtype=int)
    return [frames[i] for i in indices]

def build_prompt(action, options, retrieved_examples, frame_placeholders):
    example_text = ""
    if retrieved_examples:
        example_text = "Here are some examples of similar driving situations:\n"
        for i, ex in enumerate(retrieved_examples):
            example_text += f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}\n"
        example_text += "\nNow answer the following:\n"

    prompt = f"""{example_text}
Driving Frames:
{frame_placeholders}

Current Driver Action:
{action}

Choose the most likely justification.

Options:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Answer ONLY A, B, C, or D.
"""
    return prompt

# =====================================================
# 5. PAIRWISE VOTING EVALUATION
# =====================================================
print("=" * 80)
print(f"🚀 STARTING EVALUATION – {len(FRAME_PAIRS)} frame pairs, majority vote")
print("=" * 80)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=lambda batch: batch[0],
)

results = []
total_correct = 0
skipped = 0
all_pair_latencies = []
sample_latencies = []
answer_counter = Counter()
action_stats = defaultdict(lambda: {"correct": 0, "total": 0})
unanimous = 0
majority = 0

for batch_idx, sample in enumerate(test_loader):
    video_id = sample["video_id"]
    all_frame_paths = sample["frame_paths"]
    action = sample["action"]
    original_options = sample["options"]
    correct_idx = sample["correct_index"]
    correct_just = original_options[correct_idx]

    if len(all_frame_paths) < FRAMES_PER_VIDEO:
        print(f"⚠️ SKIP {video_id}: only {len(all_frame_paths)} frames")
        skipped += 1
        results.append({"video_id": video_id, "error": "insufficient frames"})
        continue
    if len(original_options) != 4:
        print(f"⚠️ SKIP {video_id}: {len(original_options)} options")
        skipped += 1
        results.append({"video_id": video_id, "error": "invalid options"})
        continue

    selected_frames = sample_frames(all_frame_paths, FRAMES_PER_VIDEO)
    if len(selected_frames) < 4:
        selected_frames = selected_frames + [selected_frames[0]] * (4 - len(selected_frames))

    retrieved = retrieve_similar_examples(action, video_id, RAG_TOP_K)

    sample_start = time.time()
    pair_justifications = []
    pair_details = []
    pair_latencies = []

    for (i, j) in FRAME_PAIRS:
        # Shuffle options for this pair (as in training)
        shuffled = list(enumerate(original_options))
        random.shuffle(shuffled)
        opt_texts = [opt for _, opt in shuffled]
        letter_to_just = {chr(65+k): opt for k, opt in enumerate(opt_texts)}

        placeholders = " ".join(["<image_placeholder>"] * 2)
        prompt = build_prompt(action, opt_texts, retrieved, placeholders)

        conversation = [
            {"role": "User", "content": prompt, "images": [selected_frames[i], selected_frames[j]]},
            {"role": "Assistant", "content": ""}
        ]

        try:
            start = time.time()
            with torch.no_grad():
                output = wrapper.generate(
                    conversation=conversation,
                    max_new_tokens=8,
                    do_sample=False,
                    temperature=0.0,
                    use_cache=True,
                )
            end = time.time()
            latency = end - start
            pair_latencies.append(latency)
            all_pair_latencies.append(latency)

            raw = output["text"].strip().upper()
            letter = None
            for ch in raw:
                if ch in "ABCD":
                    letter = ch
                    break
            if letter is None:
                letter = raw[0] if raw else "A"
            if letter not in "ABCD":
                letter = "A"

            chosen_just = letter_to_just[letter]
            pair_justifications.append(chosen_just)
            pair_details.append({
                "pair": f"{i}{j}",
                "chosen_letter": letter,
                "chosen_justification": chosen_just,
                "raw_output": raw,
                "latency_sec": latency,
            })
            print(f"   Pair {i}{j}: {letter} -> '{chosen_just[:40]}...' ({latency:.2f}s)")

        except Exception as e:
            print(f"💥 ERROR on {video_id} pair {i}{j}: {e}")
            pair_details.append({"pair": f"{i}{j}", "error": str(e)})
            torch.cuda.empty_cache()

    sample_latency = sum(pair_latencies) if pair_latencies else 0
    sample_latencies.append(sample_latency)

    valid = [j for j in pair_justifications if j is not None]
    if not valid:
        print(f"⚠️ No valid predictions for {video_id}, skipping")
        skipped += 1
        results.append({"video_id": video_id, "error": "no predictions"})
        continue

    vote_counter = Counter(valid)
    final_just, vote_count = vote_counter.most_common(1)[0]
    is_correct = (final_just == correct_just)

    if vote_count == len(valid):
        unanimous += 1
    elif vote_count >= len(valid)//2 + 1:
        majority += 1

    if is_correct:
        total_correct += 1

    action_stats[action]["total"] += 1
    if is_correct:
        action_stats[action]["correct"] += 1

    answer_counter[final_just] += 1

    results.append({
        "video_id": video_id,
        "action": action,
        "ground_truth_justification": correct_just,
        "final_justification": final_just,
        "vote_count": vote_count,
        "total_valid_pairs": len(valid),
        "is_correct": is_correct,
        "pair_details": pair_details,
        "retrieved_examples": retrieved,
        "sample_latency_sec": sample_latency,
    })

    print(f"{'✅' if is_correct else '❌'} [{batch_idx+1}/{len(test_loader)}] {video_id[:20]:20} | "
          f"Final: '{final_just[:40]}...' (vote {vote_count}/{len(valid)}) | {sample_latency:.2f}s")

# =====================================================
# 6. FINAL METRICS
# =====================================================
total_evaluated = len(results) - skipped
if total_evaluated == 0:
    print("No samples evaluated. Exiting.")
    exit(1)

accuracy = total_correct / total_evaluated * 100

avg_pair_lat = sum(all_pair_latencies)/len(all_pair_latencies) if all_pair_latencies else 0
std_pair_lat = np.std(all_pair_latencies) if all_pair_latencies else 0
avg_sample_lat = sum(sample_latencies)/len(sample_latencies) if sample_latencies else 0
std_sample_lat = np.std(sample_latencies) if sample_latencies else 0

action_acc = {act: stats["correct"]/stats["total"]*100 for act, stats in action_stats.items() if stats["total"]>0}
top_answers = answer_counter.most_common(10)

print("\n" + "=" * 80)
print("🎯 FINAL RESULTS (Fine‑tuned LoRA + Pairwise Voting)")
print("=" * 80)
print(f"Test samples evaluated : {total_evaluated}")
print(f"Skipped                : {skipped}")
print(f"Correct predictions    : {total_correct}")
print(f"Accuracy               : {accuracy:.2f}%")
print(f"Improvement over random: {accuracy - 25.0:.2f}%")
print(f"\nLatency (seconds):")
print(f"  Per pair      : {avg_pair_lat:.3f} ± {std_pair_lat:.3f}")
print(f"  Per sample    : {avg_sample_lat:.3f} ± {std_sample_lat:.3f}")
print(f"  Total pairs   : {sum(all_pair_latencies):.2f}s")
print(f"\nVoting agreement:")
print(f"  Unanimous     : {unanimous} ({unanimous/total_evaluated*100:.1f}%)")
print(f"  Majority (>3) : {majority} ({majority/total_evaluated*100:.1f}%)")
print(f"\nPer‑action accuracy (top 10):")
for act, acc in sorted(action_acc.items(), key=lambda x: x[1], reverse=True)[:10]:
    t = action_stats[act]["total"]
    print(f"  {act[:40]:40} : {acc:.1f}% ({action_stats[act]['correct']}/{t})")
print("=" * 80)

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "action", "final_justification", "ground_truth",
                     "is_correct", "vote_count", "total_pairs", "sample_latency_sec"])
    for r in results:
        writer.writerow([
            r.get("video_id", ""), r.get("action", ""), r.get("final_justification", ""),
            r.get("ground_truth_justification", ""), r.get("is_correct", False),
            r.get("vote_count", 0), r.get("total_valid_pairs", 0), r.get("sample_latency_sec", 0.0)
        ])

metrics = {
    "model": "deepseek-vl-1.3b-chat + LoRA",
    "lora_path": LORA_ADAPTER_PATH,
    "rag_top_k": RAG_TOP_K,
    "frames_per_video": FRAMES_PER_VIDEO,
    "total_evaluated": total_evaluated,
    "skipped": skipped,
    "correct": total_correct,
    "accuracy_percent": accuracy,
    "latency": {
        "average_pair_seconds": avg_pair_lat,
        "std_pair_seconds": std_pair_lat,
        "average_sample_seconds": avg_sample_lat,
        "std_sample_seconds": std_sample_lat,
        "total_seconds": sum(all_pair_latencies),
    },
    "voting_agreement": {
        "unanimous_count": unanimous,
        "unanimous_percent": unanimous / total_evaluated * 100,
        "majority_count": majority,
        "majority_percent": majority / total_evaluated * 100,
    },
    "per_action_accuracy_percent": action_acc,
    "most_common_final_justifications": [
        {"justification": j, "count": c, "percent": c / total_evaluated * 100}
        for j, c in top_answers
    ],
}
with open(OUTPUT_METRICS, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

print(f"\n📁 Results saved to {OUTPUT_JSON}, {OUTPUT_CSV}, {OUTPUT_METRICS}")