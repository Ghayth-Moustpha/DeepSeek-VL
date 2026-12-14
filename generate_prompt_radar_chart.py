import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RAW_DATA = {
    'p_minimal': {
        'BLEU-1': 0.10237279738089912,
        'BLEU-2': 0.0935253399208157,
        'BLEU-3': 0.09178900842525574,
        'BLEU-4': 0.09151407522327407,
        'ROUGE-L': 0.10798165120952134,
        'METEOR': 0.07745598347456492,
    },
    'p_action_justification': {
        'BLEU-1': 0.12996095115965955,
        'BLEU-2': 0.11590748555341585,
        'BLEU-3': 0.11267338932115385,
        'BLEU-4': 0.11232310611649607,
        'ROUGE-L': 0.13707807409525824,
        'METEOR': 0.10035167339833703,
    },
    'p_natural': {
        'BLEU-1': 0.15639373695170397,
        'BLEU-2': 0.1257989315784724,
        'BLEU-3': 0.12295223295588925,
        'BLEU-4': 0.12273755786880897,
        'ROUGE-L': 0.15848809528215743,
        'METEOR': 0.12758458931617217,
    },
    'p_best_native': {
        'BLEU-1': 0.15471098291990518,
        'BLEU-2': 0.13432977368851387,
        'BLEU-3': 0.1301608943222856,
        'BLEU-4': 0.12945386731001432,
        'ROUGE-L': 0.16355133121398735,
        'METEOR': 0.12381291695142987,
    },
    'p_why': {
        'BLEU-1': 0.19936471431845632,
        'BLEU-2': 0.1631609771347077,
        'BLEU-3': 0.15618801139977362,
        'BLEU-4': 0.15510371950515264,
        'ROUGE-L': 0.20330447327234852,
        'METEOR': 0.16375702898615768,
    },
    'p_why_2frames': {
        'BLEU-1': 0.20751119838035553,
        'BLEU-2': 0.17195488362278344,
        'BLEU-3': 0.16522411134634907,
        'BLEU-4': 0.16385106725690052,
        'ROUGE-L': 0.20983289881146583,
        'METEOR': 0.17168495548300347,
    },
    'p_why_rag': {
        'BLEU-1': 0.25179015874885413,
        'BLEU-2': 0.20517443640007024,
        'BLEU-3': 0.193625282070644,
        'BLEU-4': 0.18980133328164953,
        'ROUGE-L': 0.26362007769035595,
        'METEOR': 0.21158378066982897,
    },
}

metric_keys = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'ROUGE-L', 'METEOR']

DATA = {}
for name, values in RAW_DATA.items():
    DATA[name] = {
        'Overall': mean(values[m] for m in metric_keys),
        'BLEU-1': values['BLEU-1'],
        'ROUGE-L': values['ROUGE-L'],
        'METEOR': values['METEOR'],
    }

metrics = ['Overall', 'BLEU-1', 'ROUGE-L', 'METEOR']

OUT_DIR = Path('figures')
OUT_DIR.mkdir(exist_ok=True)

csv_path = OUT_DIR / 'prompt_design_radar.csv'
json_path = OUT_DIR / 'prompt_design_radar.json'
chart_path = OUT_DIR / 'prompt_design_radar.png'

with csv_path.open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Prompt', 'Overall', 'BLEU-1', 'ROUGE-L', 'METEOR'])
    for name in DATA:
        writer.writerow([name, DATA[name]['Overall'], DATA[name]['BLEU-1'], DATA[name]['ROUGE-L'], DATA[name]['METEOR']])

json_path.write_text(json.dumps(DATA, indent=2))

labels = metrics
N = len(labels)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig = plt.figure(figsize=(10, 8))
ax = plt.subplot(111, polar=True)
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)
ax.set_ylim(0, 0.35)
ax.set_yticks(np.linspace(0, 0.35, 8))
ax.set_yticklabels([f'{v:.2f}' for v in np.linspace(0, 0.35, 8)], color='gray')
ax.grid(color='gray', alpha=0.3)

highlight = ['p_why', 'p_why_2frames', 'p_why_rag']
colors = ['#9ecae1', '#6baed6', '#0d3b66']

for prompt_name in DATA:
    vals = [DATA[prompt_name][m] for m in metrics]
    vals += vals[:1]
    color = '#b0bec5'
    if prompt_name in highlight:
        color = colors[highlight.index(prompt_name)]
    alpha = 0.18 if prompt_name not in highlight else 0.45
    ax.plot(angles, vals, linewidth=2 if prompt_name in highlight else 1.3, color=color, alpha=0.95, label=prompt_name)
    ax.fill(angles, vals, color=color, alpha=alpha)

ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.08), frameon=True)
ax.set_title('Prompt Design Effect on Zero-Shot Driving Justification', pad=25)
fig.tight_layout()
fig.savefig(chart_path, dpi=300, bbox_inches='tight')

print(f'Saved chart: {chart_path}')
print(f'Saved CSV: {csv_path}')
print(f'Saved JSON: {json_path}')
for name in DATA:
    print(name, {m: round(DATA[name][m], 4) for m in metrics})
