# bddx_reader.py
import json
from pathlib import Path
from typing import Dict, List, Optional

class BDDXFramesReader:
    """
    Reads the parsed BDDX dataset JSON file and provides access to video frames,
    ground truth actions, and justifications.
    """
    def __init__(self, dataset_json_path: str):
        self.dataset_json_path = Path(dataset_json_path)
        self.data: Dict[str, Dict] = {}
        self.load()

    def load(self) -> None:
        """Load the JSON dataset."""
        if not self.dataset_json_path.exists():
            raise FileNotFoundError(f"Dataset JSON not found: {self.dataset_json_path}")
        with open(self.dataset_json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        dataset_root = self.dataset_json_path.parent
        self.data = {}
        for video_id, entry in raw_data.items():
            normalized_entry = dict(entry)
            normalized_entry["frames"] = [
                str((dataset_root / frame_path).resolve()) if not Path(frame_path).is_absolute() else frame_path
                for frame_path in entry.get("frames", [])
            ]
            self.data[video_id] = normalized_entry
        print(f"Loaded {len(self.data)} videos from {self.dataset_json_path}")

    def get_video_ids(self) -> List[str]:
        """Return list of all video IDs."""
        return list(self.data.keys())

    def get_frames(self, video_id: str) -> List[str]:
        """Return list of frame file paths for the given video."""
        return self.data.get(video_id, {}).get("frames", [])

    def get_action(self, video_id: str) -> str:
        """Return ground truth action for the video."""
        return self.data.get(video_id, {}).get("action", "")

    def get_justification(self, video_id: str) -> str:
        """Return ground truth justification for the video."""
        return self.data.get(video_id, {}).get("justification", "")

    def get_full_entry(self, video_id: str) -> Optional[Dict]:
        """Return the entire entry for a video ID."""
        return self.data.get(video_id)

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        return iter(self.data.items())
