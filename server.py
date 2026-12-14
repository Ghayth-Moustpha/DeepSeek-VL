#!/usr/bin/env python3
"""
FastAPI server for DeepSeek-VL.
Supports two endpoints:
1. POST /generate_upload – upload image files (multipart/form-data)
2. POST /generate_paths  – provide existing image paths on server (JSON)

Usage:
    pip install fastapi uvicorn python-multipart aiofiles
    python server.py
"""

import os
import tempfile
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
import aiofiles

# Adjust import path to your project structure
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ================================================
# Model configuration
# ================================================
MODEL_PATH = "deepseek-ai/deepseek-vl-1.3b-chat"
DEVICE_MAP = "auto"
OFFLOAD_FOLDER = "./offload"
MAX_MEMORY = {0: "5.9GB", "cpu": "16GB"}
IMAGE_SCALE = 1
MEMORY_PROFILE = "low_vram"

vl_wrapper = None

# ================================================
# Lifespan: load model once on startup
# ================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global vl_wrapper
    print("Loading DeepSeek-VL model...")
    vl_wrapper = DeepSeekVLWrapper(
        model_path=MODEL_PATH,
        device_map=DEVICE_MAP,
        offload_folder=OFFLOAD_FOLDER,
        offload_state_dict=True,
        max_memory=MAX_MEMORY,
        image_scale=IMAGE_SCALE,
        memory_profile=MEMORY_PROFILE,
    )
    print("Model ready.")
    yield
    print("Shutting down.")

app = FastAPI(
    title="DeepSeek-VL API",
    description="Generate text from images + prompt. Supports file upload or server-side paths.",
    version="1.0",
    lifespan=lifespan,
)

# ================================================
# Request/Response models for path-based endpoint
# ================================================
class PathGenerationRequest(BaseModel):
    prompt: str = Field(..., description="Prompt with <image_placeholder> for each image")
    image_paths: List[str] = Field(..., description="List of absolute or relative paths to images on server")
    max_new_tokens: int = Field(256, description="Maximum tokens to generate")
    temperature: float = Field(0.3, description="Sampling temperature")
    do_sample: bool = Field(True, description="Enable sampling")

class GenerationResponse(BaseModel):
    text: str = Field(..., description="Generated text")

# ================================================
# Endpoint 1: Upload files (multipart)
# ================================================
@app.post("/generate_upload", response_model=GenerationResponse)
async def generate_upload(
    prompt: str = Form(..., description="Prompt with <image_placeholder> per image"),
    images: List[UploadFile] = File(..., description="Image files to upload (JPEG/PNG)"),
    max_new_tokens: int = Form(256),
    temperature: float = Form(0.3),
    do_sample: bool = Form(True),
):
    if vl_wrapper is None:
        raise HTTPException(503, "Model not loaded")
    if not images:
        raise HTTPException(400, "At least one image required")

    temp_paths = []
    try:
        for img in images:
            suffix = os.path.splitext(img.filename)[1] or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                temp_paths.append(tmp.name)
                content = await img.read()
                async with aiofiles.open(tmp.name, "wb") as f:
                    await f.write(content)

        conversation = [
            {"role": "User", "content": prompt, "images": temp_paths},
            {"role": "Assistant", "content": ""}
        ]
        result = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            use_cache=False,
        )
        return GenerationResponse(text=result.get("text", "").strip())
    except Exception as e:
        raise HTTPException(500, f"Generation error: {str(e)}")
    finally:
        for p in temp_paths:
            try:
                os.unlink(p)
            except OSError:
                pass

# ================================================
# Endpoint 2: Use existing server-side paths (JSON)
# ================================================
@app.post("/generate_paths", response_model=GenerationResponse)
async def generate_paths(req: PathGenerationRequest):
    if vl_wrapper is None:
        raise HTTPException(503, "Model not loaded")
    if not req.image_paths:
        raise HTTPException(400, "At least one image path required")

    # Validate that all paths exist
    for path in req.image_paths:
        if not os.path.exists(path):
            raise HTTPException(404, f"Image not found: {path}")

    try:
        conversation = [
            {"role": "User", "content": req.prompt, "images": req.image_paths},
            {"role": "Assistant", "content": ""}
        ]
        result = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=req.max_new_tokens,
            do_sample=req.do_sample,
            temperature=req.temperature,
            use_cache=False,
        )
        return GenerationResponse(text=result.get("text", "").strip())
    except Exception as e:
        raise HTTPException(500, f"Generation error: {str(e)}")

# ================================================
# Health check
# ================================================
@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": vl_wrapper is not None}

# ================================================
# Run the server
# ================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)