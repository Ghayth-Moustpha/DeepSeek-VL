
import os
import random
import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

from deepseek_vl.models import VLChatProcessor
from bddx_mcq import BDDXMCQDataset


# =====================================================
# CONFIG
# =====================================================

MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"

DEVICE = "cuda"

MAX_SEQ_LEN = 48

BATCH_SIZE = 1

GRAD_ACCUM = 32

LR = 1e-4

EPOCHS = 3

FRAME_PAIRS = [(0, 1)]


# =====================================================
# ENV FIX (VERY IMPORTANT)
# =====================================================

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


# =====================================================
# SEED
# =====================================================

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


# =====================================================
# LOAD PROCESSOR
# =====================================================

processor = VLChatProcessor.from_pretrained(MODEL_PATH)
tokenizer = processor.tokenizer

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# =====================================================
# LOAD MODEL (SAFE 8-bit)
# =====================================================

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "4.8GiB", "cpu": "48GiB"},
)

model.config.use_cache = False


# =====================================================
# FREEZE EVERYTHING
# =====================================================

for p in model.parameters():
    p.requires_grad = False


# =====================================================
# APPLY LORA (ONLY LLM PART)
# =====================================================

lora_config = LoraConfig(
    r=2,
    lora_alpha=4,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model.language_model = get_peft_model(
    model.language_model,
    lora_config
)

model.language_model.train()


# =====================================================
# DATASET
# =====================================================

dataset = BDDXMCQDataset("dataset/bdd_x_mcq")


# =====================================================
# BUILD SAMPLE
# =====================================================

def build_sample(sample):

    i, j = FRAME_PAIRS[0]

    images = [
        Image.open(sample["frame_paths"][i]).convert("RGB").resize((224, 224)),
        Image.open(sample["frame_paths"][j]).convert("RGB").resize((224, 224)),
    ]

    options = sample["options"]
    correct = sample["correct_index"]

    prompt = f"""
Driving Frames:
<image_placeholder> <image_placeholder>

Action:
{sample['action']}

A. {options[0]}
B. {options[1]}
C. {options[2]}
D. {options[3]}

Answer ONLY A/B/C/D
"""

    conversation = [
        {"role": "User", "content": prompt},
        {"role": "Assistant", "content": chr(65 + correct)}
    ]

    return conversation, images


# =====================================================
# COLLATE (CRITICAL: USE PROCESSOR ONLY)
# =====================================================

def collate_fn(batch):

    sample = batch[0]

    conversation, images = build_sample(sample)

    inputs = processor(
        conversations=conversation,
        images=images,
        force_batchify=True,
    )

    inputs = inputs.to(DEVICE)

    # labels = shift for LM loss
    labels = inputs.input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100

    inputs.labels = labels

    return inputs


loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    collate_fn=collate_fn
)


# =====================================================
# OPTIMIZER
# =====================================================

optimizer = torch.optim.AdamW(
    model.language_model.parameters(),
    lr=LR
)


# =====================================================
# TRAIN LOOP (STABLE MULTIMODAL PATH)
# =====================================================

model.train()

for epoch in range(EPOCHS):

    print(f"\n===== EPOCH {epoch+1} =====")

    for step, batch in enumerate(loader):

        batch = batch.to(DEVICE)

        batch.pixel_values = batch.pixel_values.half()

        # =================================================
        # IMPORTANT: DO NOT CALL model()
        # USE language_model ONLY
        # =================================================

        outputs = model.language_model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            pixel_values=batch.pixel_values,
            labels=batch.labels,
        )

        loss = outputs.loss / GRAD_ACCUM

        loss.backward()

        if (step + 1) % GRAD_ACCUM == 0:
            optimizer.step()
            optimizer.zero_grad()

        if step % 10 == 0:
            print(f"step {step} | loss {loss.item() * GRAD_ACCUM:.4f}")


print("TRAINING COMPLETE")
model.save_pretrained("./deepseek_lora_finetuned")

