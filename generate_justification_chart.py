import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = {
    "S2VT": {"B4": 6.3, "METEOR": 11.2},
    "S2VT++": {"B4": 5.8, "METEOR": 10.9},
    "SAA": {"B4": 7.1, "METEOR": 12.2},
    "WAA": {"B4": 7.3, "METEOR": 12.2},
    "ADAPT": {"B4": 11.4, "METEOR": 15.2},
    "DriveGPT4": {"B4": 9.4, "METEOR": 14.6},
    "RAG-Driver": {"B4": 11.1, "METEOR": 14.8},
    "Ours (LightRAG-Driver)": {"B4": 18.98, "METEOR": 21.16},
}

# To match the paper's RAG-Driver comparison, we keep the final comparison focused on the
# directly comparable justification metrics: B4 and METEOR.

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

csv_path = OUT_DIR / "justification_comparison.csv"
json_path = OUT_DIR / "justification_comparison.json"
chart_path = OUT_DIR / "justification_comparison.png"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Method", "B4", "METEOR"])
    for method in DATA:
        writer.writerow([method, DATA[method]["B4"], DATA[method]["METEOR"]])

json_path.write_text(json.dumps(DATA, indent=2))

methods = list(DATA.keys())
B4 = [DATA[m]["B4"] for m in methods]
METEOR = [DATA[m]["METEOR"] for m in methods]

x = range(len(methods))
fig, ax = plt.subplots(figsize=(14, 8))
bar_width = 0.32
ax.bar([i - bar_width/2 for i in x], B4, width=bar_width, label='BLEU-4', color='#4C78A8')
ax.bar([i + bar_width/2 for i in x], METEOR, width=bar_width, label='METEOR', color='#F58518')

ax.set_xticks(list(x))
ax.set_xticklabels(methods, rotation=25, ha='right', fontsize=10)
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('BDD-X Justification Comparison: Baselines vs RAG-Driver vs Ours', fontsize=16)
ax.grid(axis='y', linestyle='--', alpha=0.35)
ax.legend(frameon=True)
ax.set_axisbelow(True)

for i, value in enumerate(B4):
    ax.text(i - bar_width/2, value + 0.5, f'{value:.2f}', ha='center', va='bottom', fontsize=9)
for i, value in enumerate(METEOR):
    ax.text(i + bar_width/2, value + 0.5, f'{value:.2f}', ha='center', va='bottom', fontsize=9)

fig.tight_layout()
fig.savefig(chart_path, dpi=300)
print(f"Saved chart to {chart_path}")
print(f"Saved CSV to {csv_path}")
print(f"Saved JSON to {json_path}")
print("\nJustification comparison table:")
for method in methods:
    print(f"{method}: B4={DATA[method]['B4']:.2f}, METEOR={DATA[method]['METEOR']:.2f}")
