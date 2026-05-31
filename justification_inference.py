import json
import csv
import torch
from deepseek_on_BDDX.bddx_reader import BDDXFramesReader
from deepseek_on_BDDX.deepseek_wrapper import DeepSeekVLWrapper

# ------------------------------
# Configuration
# ------------------------------
model_path = "deepseek-ai/deepseek-vl-1.3b-chat"
num_videos_to_test = 5
num_of_frames_to_use = 4       
output_json = "results.json"
output_csv = "results.csv"

# ------------------------------
# Load BDDX dataset
# ------------------------------
bddx_reader = BDDXFramesReader("deepseek_on_BDDX/BDDX_Processed/bddx_dataset.json")

# Load model with low‑VRAM settings
vl_wrapper = DeepSeekVLWrapper(
    model_path=model_path,
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
    max_memory={0: "5.6GB", "cpu": "16GB"},
    image_scale=1,           \
    memory_profile="low_vram",
)

results = []

# ------------------------------
# Main loop
# ------------------------------
for idx, (video_id, video_data) in enumerate(bddx_reader):
    if idx >= num_videos_to_test:
        break

    # Take first N frames
    # frames = video_data["frames"][:num_of_frames_to_use] 
    # use ramdom N frames 
    frames = random.sample(video_data["frames"], num_of_frames_to_use)
    action = video_data["action"]
    ground_truth_justification = video_data["justification"]

    # One placeholder per frame
    placeholders = " ".join(["<image_placeholder>"] * len(frames))

    conversation = [
        {
            "role": "User",
            "content": f"{placeholders} action: {action} , justification: ",
            "images": frames,
        },
        {"role": "Assistant", "content": ""},
    ]

    try:
        
        payload = vl_wrapper.generate(
            conversation=conversation,
            max_new_tokens=128,          
            do_sample=False,
            use_cache=True,
        )
        answer = payload["text"].strip()

        # --- Force immediate memory release ---
        # Delete any remaining temporary tensors
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Store result
        results.append({
            "video_id": video_id,
            "ground_truth_action": action,
            "ground_truth_justification": ground_truth_justification,
            "model_justification": answer
        })

        print(f"\n✅ [{idx+1}/{num_videos_to_test}] Video: {video_id}")
        print(f"   Model output: {answer[:200]}...")

    except Exception as e:
        print(f"\n❌ Error processing video {video_id}: {str(e)}")
        results.append({
            "video_id": video_id,
            "error": str(e),
            "ground_truth_action": action,
            "ground_truth_justification": ground_truth_justification
        })
        # Clean up even on error
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ------------------------------
# Save results
# ------------------------------
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n📁 Results saved to {output_json}")

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video_id", "ground_truth_action", "model_justification", "ground_truth_justification"])
    for r in results:
        writer.writerow([
            r["video_id"],
            r.get("ground_truth_action", ""),
            r.get("model_justification", ""),
            r.get("ground_truth_justification", "")
        ])
print(f"📁 Results saved to {output_csv}")

print("\n🎉 All done! Compare 'model_justification' vs 'ground_truth_justification'.")