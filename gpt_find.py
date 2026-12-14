import json
import csv
import re
import torch
import numpy as np
import time
from collections import defaultdict
from transformers import AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import MultiModalityCausalLM
from deepseek_vl.utils import conversation as conv_utils   # if needed for image preprocessing
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader

# =====================================================
# CONFIG
# =====================================================

MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
LORA_PATH = "./deepseek_lora_finetuned"          # directory with your LoRA adapters
NUM_VIDEOS_TO_TEST = 100
NUM_FRAMES = 4
OUTPUT_JSON = "results_finetuned.json"
OUTPUT_CSV = "results_finetuned.csv"
NUM_CHOICES = 4
RAG_TOP_K = 3

# =====================================================
# DATASET & RETRIEVAL (same as before)
# =====================================================

bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")
all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"]
    })
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

print("Building retrieval index...")
retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
retrieval_corpus = [f"Action: {item['action']} Justification: {item['justification']}" for item in all_items]
corpus_embeddings = retrieval_model.encode(
    retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

def retrieve_similar_examples(action, current_idx, k=3):
    query_embedding = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
    similarities = corpus_embeddings @ query_embedding
    similarities[current_idx] = -1
    top_indices = similarities.argsort()[-k:][::-1]
    return [{"action": all_items[i]["action"],
             "justification": all_items[i]["justification"],
             "score": float(similarities[i])} for i in top_indices]

# =====================================================
# LOAD FINE‑TUNED MODEL (8‑bit + LoRA)
# =====================================================

print("Loading base model in 8‑bit...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
    bnb_8bit_compute_dtype=torch.float16,
)

base_model = MultiModalityCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "5GB", "cpu": "20GB"},
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

print("Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()
print("✅ Fine‑tuned model ready.")

# We need a function to prepare multimodal input (images + text)
# DeepSeek‑VL expects a conversation with image placeholders.
# The following is a simplified version using the model's processor.
# If your model has a `processor` attribute, use that. Otherwise, we'll
# replicate the logic from DeepSeekVLWrapper.

from deepseek_vl.models import VLChatProcessor
from deepseek_vl.utils.load import load_pil_images

processor = VLChatProcessor.from_pretrained(MODEL_PATH)

def prepare_inputs(prompt, images):
    """Convert prompt string + list of PIL images to model inputs."""
    conversation = [
        {"role": "User", "content": prompt, "images": images},
        {"role": "Assistant", "content": ""}
    ]
    # Process conversation
    prepare_inputs = processor(
        conversations=conversation,
        images=images,
        force_batchify=True
    ).to(model.device)
    return prepare_inputs

# =====================================================
# METRICS
# =====================================================

results = []
latencies = []
correct_count = 0
confusion = defaultdict(lambda: defaultdict(int))
start_time = time.perf_counter()

# =====================================================
# EVALUATION LOOP
# =====================================================

for idx, (video_id, video_data) in enumerate(bddx_reader):
    if idx >= NUM_VIDEOS_TO_TEST:
        break

    current_idx = next((i for i, item in enumerate(all_items) if item["video_id"] == video_id), idx)
    frames = video_data["frames"][:NUM_FRAMES]   # list of PIL images

    action = video_data["action"]
    correct_justification = video_data["justification"]

    all_justifications = [item["justification"] for item in all_items]
    wrong_justifications = np.random.choice(
        [j for j in all_justifications if j != correct_justification],
        size=NUM_CHOICES-1, replace=False
    ).tolist()
    options = [correct_justification] + wrong_justifications
    np.random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_justification))

    retrieved_examples = retrieve_similar_examples(action, current_idx, RAG_TOP_K)
    example_text = "\n".join([f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
                              for i, ex in enumerate(retrieved_examples)])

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

    try:
        t0 = time.perf_counter()

        # Prepare inputs
        inputs = prepare_inputs(prompt, frames)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=0.0,
                use_cache=True,
            )
        # Decode
        raw_answer = processor.tokenizer.decode(outputs[0], skip_special_tokens=True)

        latency = time.perf_counter() - t0
        latencies.append(latency)

        # Extract letter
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

        print(f"[{idx+1}/{NUM_VIDEOS_TO_TEST}] {video_id[:10]} | {model_choice} | {correct_letter} | {'✓' if is_correct else '✗'}")

    except Exception as e:
        print(f"Error on {video_id}: {e}")
        results.append({"video_id": video_id, "error": str(e)})

# =====================================================
# FINAL METRICS (same as before)
# =====================================================

valid = [r for r in results if "correct" in r]
accuracy = correct_count / len(valid) if valid else 0
lat = np.array(latencies)
lat_mean = float(np.mean(lat)) if len(lat) else 0
lat_p95 = float(np.percentile(lat, 95)) if len(lat) else 0
lat_p99 = float(np.percentile(lat, 99)) if len(lat) else 0

labels = ["A", "B", "C", "D"]
precision, recall, f1 = {}, {}, {}
for l in labels:
    tp = confusion[l][l]
    fp = sum(confusion[x][l] for x in labels if x != l)
    fn = sum(confusion[l][x] for x in labels if x != l)
    precision[l] = tp / (tp+fp) if (tp+fp) else 0
    recall[l] = tp / (tp+fn) if (tp+fn) else 0
    f1[l] = 2 * precision[l] * recall[l] / (precision[l]+recall[l]) if (precision[l]+recall[l]) else 0
macro_f1 = sum(f1.values()) / len(f1)
total_time = time.perf_counter() - start_time
throughput = len(valid) / total_time if total_time else 0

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

with open(OUTPUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "gt", "pred", "correct", "latency"])
    for r in results:
        writer.writerow([r.get("video_id"), r.get("gt"), r.get("pred"), r.get("correct"), r.get("latency")])