import json
from app.models.deepseek_vl import DeepSeekVLDriver

driver = DeepSeekVLDriver(verbose=True)

car_speed = 50   # km/h – change as needed

# Descriptive tasks (run first)
descriptive_tasks = {
    "scene_description": {
        "prompt": """Describe the driving scene in a few sentences.
Include: road type, surroundings, weather, time of day, and overall scene.""",
        "max_new_tokens": 1000
    },
    "object_listing": {
        "prompt": """List the main objects visible in this driving scene (e.g., cars, pedestrians, traffic lights, signs)
and tell me their approximate positions (left, center, or right).""",
        "max_new_tokens": 1000
    },
    "drivable_area": {
        "prompt": """Look at the road ahead. Is it clear to drive forward?
If not, what obstacles or traffic rules are blocking the path? Explain briefly.""",
        "max_new_tokens": 1000
    },
    "lane_description": {
        "prompt": """Describe the lane markings and lane availability.
How many lanes? Are the markings solid or dashed? Is the lane clear or blocked?""",
        "max_new_tokens": 1000
    }
}

image_path = "./7ee5d536-808b2dd5.jpg"  
all_results = {}

# 1. Run all descriptive tasks
for task_name, task_info in descriptive_tasks.items():
    print(f"\n--- Task: {task_name} ---")
    response = driver.analyze(
        prompt=task_info["prompt"],
        image_paths=image_path,
        max_new_tokens=task_info["max_new_tokens"],
        do_sample=False,
        repetition_penalty=1.05
    )
    print("Answer:\n", response)
    all_results[task_name] = response

# 2. Build a concise multiple‑choice prompt with context
decision_prompt = f"""You are a cautious autonomous driving system at {car_speed} km/h.
Safety is the highest priority. Never accelerate if there is any potential risk.

Previous scene analysis:
- Scene: {all_results['scene_description'][:500]}
- Objects: {all_results['object_listing'][:400]}
- Drivable area: {all_results['drivable_area'][:400]}
- Lanes: {all_results['lane_description'][:400]}

Choose ONLY ONE action.


Your choice:"""

# 3. Run driving decision with strict parameters
print("\n--- Task: driving_decision ---")
response = driver.analyze(
    prompt=decision_prompt,
    image_paths=image_path,
    max_new_tokens=1000,          # force a short answer
    do_sample=True,             # enable sampling to avoid repetition
    temperature=0.1,            # low temperature = more focused
    repetition_penalty=1.1      # slightly higher to discourage repetition
)
print("Answer:\n", response)
all_results["driving_decision"] = response

# Save all results
with open("driving_analysis_text.json", "w") as f:
    json.dump(all_results, f, indent=2)

driver.close()