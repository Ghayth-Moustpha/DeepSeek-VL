import json
import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from deepseek_vl.models import VLChatProcessor 
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader

# =====================================================
# Configuration
# =====================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
NUM_FRAMES = 4
RAG_TOP_K = 3
NUM_CHOICES = 4
MAX_SEQ_LEN = 1024
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
OUTPUT_DIR = "./deepseek_vl_finetuned"
DATASET_JSON = "deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json"

# Use only a subset for testing (set to None for full dataset)
SUBSET_SIZE = 5000   # Change to None to use all 16390

# =====================================================
# Load Dataset & Build Retrieval Index
# =====================================================
print("Loading dataset...")
bddx_reader = BDDXFramesReader(DATASET_JSON)

all_items = []
for vid, data in bddx_reader:
    all_items.append({
        "video_id": vid,
        "action": data["action"],
        "justification": data["justification"]
    })
bddx_reader = BDDXFramesReader(DATASET_JSON)

print("Building retrieval index...")
retrieval_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
# Move to GPU if available
if torch.cuda.is_available():
    retrieval_model = retrieval_model.to("cuda")
retrieval_corpus = [f"Action: {item['action']} Justification: {item['justification']}" for item in all_items]
corpus_embeddings = retrieval_model.encode(
    retrieval_corpus,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

def retrieve_similar_examples(action, current_idx, k=RAG_TOP_K):
    query_embedding = retrieval_model.encode(action, convert_to_numpy=True, normalize_embeddings=True)
    similarities = corpus_embeddings @ query_embedding
    similarities[current_idx] = -1
    top_indices = similarities.argsort()[-k:][::-1]
    return [{"action": all_items[i]["action"], "justification": all_items[i]["justification"],
             "score": float(similarities[i])} for i in top_indices]

def sample_frames(frames, n_frames):
    if len(frames) <= n_frames:
        return frames
    indices = np.linspace(0, len(frames)-1, n_frames, dtype=int)
    return [frames[i] for i in indices]

# =====================================================
# Build Training Dataset
# =====================================================
print("Preparing training dataset...")
train_samples = []

for idx, (video_id, video_data) in enumerate(bddx_reader):
    if SUBSET_SIZE and idx >= SUBSET_SIZE:
        break

    current_idx = next((i for i, item in enumerate(all_items) if item["video_id"] == video_id), idx)
    frames = sample_frames(video_data["frames"], NUM_FRAMES)
    action = video_data["action"]
    correct_justification = video_data["justification"]

    # Create distractors
    all_justifications = [item["justification"] for item in all_items]
    wrong = np.random.choice([j for j in all_justifications if j != correct_justification],
                             size=NUM_CHOICES-1, replace=False).tolist()
    options = [correct_justification] + wrong
    np.random.shuffle(options)
    correct_letter = chr(65 + options.index(correct_justification))

    # Retrieve similar examples
    retrieved = retrieve_similar_examples(action, current_idx, RAG_TOP_K)
    example_text = "\n".join([f"\nExample {i+1}\nAction:\n{ex['action']}\nJustification:\n{ex['justification']}"
                              for i, ex in enumerate(retrieved)])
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

Options:
A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Answer ONLY A, B, C, or D.
"""

    # Conversation format expected by the model (but we will tokenize as plain text)
    conversation = [
        {"role": "User", "content": prompt, "images": frames},
        {"role": "Assistant", "content": correct_letter}
    ]
    train_samples.append({
        "conversation": conversation,
        "target": correct_letter
    })

print(f"Prepared {len(train_samples)} training samples.")

# =====================================================
# Load Tokenizer and Model (4-bit QLoRA)
# =====================================================
print("Loading tokenizer and model in 4-bit...")

# Tokenizer (directly, without processor)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Load model using the custom class (avoids auto‑class issues)
from deepseek_vl.models import MultiModalityCausalLM
model = MultiModalityCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

# Apply LoRA (no gradient checkpointing, no prepare_model_for_kbit_training)
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # language model attention layers
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =====================================================
# Tokenize Dataset
# =====================================================
def tokenize_function(examples):
    input_texts = []
    for conv in examples["conversation"]:
        user_part = conv[0]["content"]
        assistant_answer = conv[1]["content"]
        # Simple formatting: the model expects "User: ... Assistant: ..."
        text = f"User: {user_part}\nAssistant: {assistant_answer}"
        input_texts.append(text)
    tokenized = tokenizer(input_texts, truncation=True, max_length=MAX_SEQ_LEN, padding="max_length")
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

dataset = Dataset.from_list(train_samples)
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["conversation", "target"])

# =====================================================
# Training Arguments
# =====================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    fp16=True,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    remove_unused_columns=False,
    report_to="none",
    optim="paged_adamw_8bit",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# =====================================================
# Train
# =====================================================
print("Starting training...")
trainer.train()

# Save the final LoRA adapters
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"LoRA adapters saved to {OUTPUT_DIR}")