#!/usr/bin/env python3
"""
BDDX-MCQ Parser
- Reads original info JSONs (with car_info)
- Selects the 4 most relevant frames based on the driving action signals
- Extracts and saves those frames
- Builds a multiple‑choice QA dataset with 3 random distractors
"""

import json
import os
import random
import numpy as np
from pathlib import Path
import cv2
from tqdm import tqdm
import glob


# ----------------------------------------------------------------------
# Frame selection logic (adapted from previous answer)
# ----------------------------------------------------------------------
def select_best_frames(action_text, car_info, num_frames=4):
    """
    Returns the indices of the most relevant frames for the action.
    Indices are sorted ascending (chronological order).
    """
    action = action_text.lower()
    speed = np.array(car_info["speed"])
    acc = np.array(car_info["acceleration"])
    course = np.array(car_info["course"])
    curvature = np.array(car_info["curvature"])

    yaw_rate = np.abs(np.diff(course, prepend=course[0]))

    if "turn" in action or "right" in action or "left" in action or "angle" in action:
        movement_mask = speed > 0.05
        scores = yaw_rate.copy()
        scores[~movement_mask] = 0

    elif "stop" in action or "brake" in action:
        decel = -acc  # positive = braking
        movement_mask = speed > 0.05
        decel[~movement_mask] = 0
        scores = decel

    elif "accelerat" in action:
        speed_increasing = np.diff(speed, prepend=speed[0]) > 0
        acc_pos = np.maximum(acc, 0)
        acc_pos[~speed_increasing] = 0
        scores = acc_pos

    elif "reverse" in action:
        # low speed + high turning
        speed_norm = speed / (speed.max() + 1e-6)
        low_speed_score = 1.0 - speed_norm
        turning_score = yaw_rate / (yaw_rate.max() + 1e-6)
        scores = low_speed_score * 0.5 + turning_score * 0.5

    else:
        # fallback: frames with the highest acceleration magnitude + yaw
        acc_abs = np.abs(acc)
        scores = acc_abs / (acc_abs.max() + 1e-6) + yaw_rate / (yaw_rate.max() + 1e-6)

    # Get top-k indices, then sort them chronologically
    top_indices = np.argsort(scores)[::-1][:num_frames]
    chronological_indices = sorted(top_indices.tolist())
    return chronological_indices


# ----------------------------------------------------------------------
# Main MCQ Parser
# ----------------------------------------------------------------------
class BDDXMCQParser:
    """
    Generates a multiple-choice QA dataset from BDDX with
    frame selection based on driving signals.

    Parameters:
    -----------
    info_path : str
        Path to the directory containing original info JSON files.
    videos_path : str
        Path to the directory containing MP4 video files.
    output_frames_dir : str
        Where to save the extracted best frames.
    output_json : str
        Path for the final MCQ JSON file.
    frames_per_video : int (default 4)
        Number of best frames to select and save.
    seed : int (default 42)
        Random seed for reproducible distractor selection.
    """

    def __init__(self, info_path, videos_path,
                 output_frames_dir="mcq_frames",
                 output_json="bddx_mcq.json",
                 frames_per_video=4,
                 seed=42):
        self.info_path = Path(info_path)
        self.videos_path = Path(videos_path)
        self.output_frames_dir = Path(output_frames_dir)
        self.output_json = output_json
        self.frames_per_video = frames_per_video
        self.seed = seed

        random.seed(seed)
        np.random.seed(seed)

        self.output_frames_dir.mkdir(parents=True, exist_ok=True)

    def _parse_comment(self, comment_list):
        """Extract action and justification from comment list."""
        action = ""
        justification = ""
        for item in comment_list:
            if "action" in item:
                action = item["action"].strip()
            elif "justification" in item:
                justification = item["justification"].strip()
        return action, justification

    def _load_all_info(self):
        """
        Load all info JSONs and return a list of dicts:
        video_id, action, justification, car_info, video_path
        """
        json_files = list(self.info_path.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"No JSON files in {self.info_path}")

        all_data = []
        for json_file in tqdm(json_files, desc="Reading info"):
            with open(json_file, 'r', encoding='utf-8') as f:
                info = json.load(f)

            video_rel = info.get("video")
            if not video_rel:
                continue

            # Resolve video file
            video_filename = Path(video_rel).name
            video_path = self.videos_path / video_filename
            if not video_path.exists():
                # fallback search by name
                matches = glob.glob(str(self.videos_path / "*.mp4"))
                for m in matches:
                    if video_filename in m:
                        video_path = Path(m)
                        break

            if not video_path.exists():
                print(f"Warning: Video not found for {video_filename}")
                continue

            video_id = video_path.stem
            action, justification = self._parse_comment(info.get("comment", []))
            car_info = info.get("car_info", {})

            # Quick validation of car_info
            if not all(k in car_info for k in ("speed", "acceleration", "course", "curvature")):
                print(f"Warning: Missing car_info keys for {video_id}, skipping.")
                continue

            all_data.append({
                "video_id": video_id,
                "action": action,
                "justification": justification,
                "car_info": car_info,
                "video_path": video_path
            })

        return all_data

    def _extract_specific_frames(self, video_path, frame_indices, video_id):
        """
        Extract exact frames at given 0‑based indices from the video.
        Saves them as 'frame_00.jpg', 'frame_01.jpg', ... inside video folder.
        Returns list of saved paths in chronological order.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_dir = self.output_frames_dir / video_id
        out_dir.mkdir(parents=True, exist_ok=True)

        saved = []
        for i, idx in enumerate(frame_indices):
            if idx >= total_frames:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                path = out_dir / f"frame_{i:02d}.jpg"
                cv2.imwrite(str(path), frame)
                saved.append(str(path))
        cap.release()
        return saved

    def build_mcq(self):
        """Main method: generate MCQ dataset."""
        data = self._load_all_info()
        if not data:
            print("No valid data loaded.")
            return

        # Build a set of all unique justifications for distractor sampling
        all_justifications = sorted({d["justification"] for d in data})
        print(f"Loaded {len(data)} videos, {len(all_justifications)} unique justifications.")

        mcq_entries = []

        for entry in tqdm(data, desc="Processing videos"):
            video_id = entry["video_id"]
            action = entry["action"]
            correct_just = entry["justification"]
            car_info = entry["car_info"]
            video_path = entry["video_path"]

            # Select best frame indices
            try:
                best_idxs = select_best_frames(action, car_info, num_frames=self.frames_per_video)
            except Exception as e:
                print(f"Frame selection failed for {video_id}: {e}")
                continue

            # Extract frames
            frames = self._extract_specific_frames(video_path, best_idxs, video_id)
            if len(frames) < 1:
                print(f"Could not extract frames for {video_id}")
                continue

            # Build distractor pool (all unique justifications except this video's)
            distractors_pool = [j for j in all_justifications if j != correct_just]
            num_distractors = min(3, len(distractors_pool))
            if num_distractors < 3:
                print(f"Warning: Only {num_distractors} distractors available for {video_id}")

            random_distractors = random.sample(distractors_pool, num_distractors)

            # Combine and shuffle
            all_options = [correct_just] + random_distractors
            random.shuffle(all_options)
            correct_index = all_options.index(correct_just)

            mcq_entries.append({
                "video_id": video_id,
                "action": action,
                "question": f"Why did the driver {action}?",
                "options": all_options,
                "correct_answer_index": correct_index,
                "correct_justification": correct_just,
                "frames": frames,
                "frame_indices": best_idxs
            })

        # Save final MCQ JSON
        with open(self.output_json, 'w', encoding='utf-8') as f:
            json.dump(mcq_entries, f, indent=2, ensure_ascii=False)

        print(f"\n✅ MCQ dataset created with {len(mcq_entries)} entries.")
        print(f"   Frames saved to: {self.output_frames_dir}")
        print(f"   JSON saved to: {self.output_json}")


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":
    parser = BDDXMCQParser(
        info_path="deepseek_on_BDDX/BDDX_Processed/info",
        videos_path="deepseek_on_BDDX/BDDX_Processed/videos",
        output_frames_dir="bddx_mcq_frames",
        output_json="bddx_mcq.json",
        frames_per_video=4,          # top‑4 most relevant frames
        seed=42
    )
    parser.build_mcq()