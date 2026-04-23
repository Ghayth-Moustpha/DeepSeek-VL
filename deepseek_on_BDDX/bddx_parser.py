import json
import os
from pathlib import Path
import cv2
from tqdm import tqdm
import glob


class BDDXParser:
    """
    Parser for the BDDX dataset (processed version).

    Input:
        info_path: path to the directory containing JSON info files
                   (e.g., 'deepseek_on_BDDX/BDDX_Processed/info/')
        videos_path: path to the directory containing video files
                     (e.g., 'deepseek_on_BDDX/BDDX_Processed/video/')

    Output:
        1. Extracts frames from each video and saves them in a structured directory
           (e.g., frames/video_id/frame_000001.jpg).
        2. Generates a single JSON file with the format:
        {
            "video_id": {
                "frames": ["path/to/frame_000001.jpg", ...],
                "action": "The car is stopped",
                "justification": "because the light is red."
            },
            ...
        }
    """

    def __init__(self, info_path: str, videos_path: str, output_frames_dir: str = "extracted_frames",
                 output_json: str = "bddx_parsed.json", frames_per_video: int = 16):
        self.info_path = Path(info_path)
        self.videos_path = Path(videos_path)
        self.output_frames_dir = Path(output_frames_dir)
        self.output_json = output_json
        self.frames_per_video = frames_per_video  # Number of frames to uniformly sample per video

        self.output_frames_dir.mkdir(parents=True, exist_ok=True)

    def _extract_video_id(self, video_path: str) -> str:
        """Extract video_id from video filename or path."""
        return Path(video_path).stem

    def _parse_comment(self, comment_list: list) -> tuple[str, str]:
        """Parse the comment list into action and justification."""
        action = ""
        justification = ""

        for item in comment_list:
            if "action" in item:
                action = item["action"].strip()
            elif "justification" in item:
                justification = item["justification"].strip()

        return action, justification

    def _extract_frames(self, video_path: Path, video_id: str) -> list[str]:
        """Extract uniformly sampled frames from video and save them."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Warning: Could not open video {video_path}")
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return []

        # Uniformly sample frames
        frame_indices = [int(i * total_frames / self.frames_per_video) for i in range(self.frames_per_video)]

        frame_dir = self.output_frames_dir / video_id
        frame_dir.mkdir(parents=True, exist_ok=True)

        saved_frames = []
        frame_count = 0

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_path = frame_dir / f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                saved_frames.append(str(frame_path))
                frame_count += 1
            else:
                # If we can't read a frame, stop
                break

        cap.release()
        return saved_frames

    def parse(self):
        """Main parsing function."""
        data = {}

        # Find all JSON info files
        json_files = list(self.info_path.glob("*.json"))
        if not json_files:
            print(f"No JSON files found in {self.info_path}")
            return

        print(f"Found {len(json_files)} info files. Starting parsing...")

        for json_file in tqdm(json_files):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    info = json.load(f)

                video_rel_path = info.get("video")
                if not video_rel_path:
                    continue

                # Resolve full video path (handles both relative and absolute)
                video_path = self.videos_path / Path(video_rel_path).name

                if not video_path.exists():
                    # Fallback: try to find by name
                    possible_videos = glob.glob(str(self.videos_path / "*.mp4"))
                    for v in possible_videos:
                        if Path(video_rel_path).name in v:
                            video_path = Path(v)
                            break

                if not video_path.exists():
                    print(f"Warning: Video not found for {json_file.name}: {video_path}")
                    continue

                video_id = self._extract_video_id(video_path)

                # Parse action and justification
                comment = info.get("comment", [])
                action, justification = self._parse_comment(comment)

                # Extract frames
                frames = self._extract_frames(video_path, video_id)

                if not frames:
                    print(f"Warning: No frames extracted for video {video_id}")
                    continue

                # Store in output format
                data[video_id] = {
                    "frames": frames,
                    "action": action,
                    "justification": justification
                }

            except Exception as e:
                print(f"Error processing {json_file.name}: {e}")
                continue

        # Save the parsed JSON
        with open(self.output_json, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"\nParsing completed!")
        print(f"   - Extracted frames saved to: {self.output_frames_dir}")
        print(f"   - Parsed data saved to: {self.output_json}")
        print(f"   - Total videos processed: {len(data)}")


# Example usage:
if __name__ == "__main__":
    parser = BDDXParser(
        info_path="deepseek_on_BDDX/BDDX_Processed/info",
        videos_path="deepseek_on_BDDX/BDDX_Processed/videos",
        output_frames_dir="bddx_frames",
        output_json="bddx_dataset.json",
        frames_per_video=16 
    )
    parser.parse()