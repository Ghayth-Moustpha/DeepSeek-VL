# bddx_mcq.py
import json
from pathlib import Path
from typing import Dict, List, Union, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class BDDXMCQDataset(Dataset):
    """
    Returns:
        - frame_paths: List[str] – absolute paths to the 4 frame images.
        - frames_tensor: torch.Tensor of shape (4, C, H, W) – optional.
    """
    def __init__(self, data_dir: str, transform: transforms.Compose = None):
        self.data_dir = Path(data_dir).resolve()
        self.transform = transform if transform is not None else transforms.ToTensor()
        json_path = self.data_dir / "bddx_mcq.json"
        with open(json_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_id = sample["video_id"]

        # Absolute paths to frame images
        frame_paths = [str(self.data_dir / fp) for fp in sample["frames"]]

        # Optionally also load tensors (if needed elsewhere)
        tensors = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            if self.transform:
                tensors.append(self.transform(img))
        frames_tensor = torch.stack(tensors, dim=0) if tensors else torch.tensor([])

        return {
            "video_id": video_id,
            "frame_paths": frame_paths,
            "frames_tensor": frames_tensor,
            "question": sample["question"],
            "options": sample["options"],
            "correct_index": sample["correct_answer_index"],
            "action": sample["action"],
        }