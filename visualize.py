import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

df = pd.read_csv("data/ablation_results.csv")

# Accuracy değerlerini sayıya çevir
def parse_mean(val):
    return float(val.split('±')[0].strip())

def parse_std(val):
    return float(val.split('±')[1].strip())

df['Acc_mean'] = df['Accuracy'].apply(parse_mean)
df['Acc_std']  = df['Accuracy'].apply(parse_std)
df['F1_mean']  = df['F1'].apply(parse_mean)
df['AUC_mean'] = df['AUC'].apply(parse_mean)

# Sırala
df = df.sort_values('Acc_mean', ascending=True).reset_index(drop=True)

# Renk: tek grup, ikili, üçlü, tam
def get_color(name):
    n = name.count('+')
    if n == 0: return '#4C72B0'   # mavi — tek grup
    if n == 1: return '#55A868'   # yeşil — ikili
    if n == 2: return '#C44E52'   # kırmızı — üçlü
    return '#8172B2'              # mor — tam

colors = [get_color(n) for n in df['Kombinasyon']]

# ── FİGÜR ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 7))
fig.suptitle('Ablation Study: Feature Group Contributions\nEEG-Based ADHD Classification',
             fontsize=14, fontweight='bold', y=1.01)

metrics = [
    ('Acc_mean', 'Acc_std', 'Accuracy (%)', 55, 85),
    ('F1_mean',  None,      'F1-Score (%)', 55, 85),
    ('AUC_mean', None,      'AUC-ROC (%)',  55, 90),
]

for ax, (col, std_col, xlabel, ymin, ymax) in zip(axes, metrics):
    bars = ax.barh(df['Kombinasyon'], df[col], color=colors,
                   edgecolor='white', linewidth=0.5, height=0.65)

    # Error bar sadece Accuracy'de
    if std_col:
        ax.barh(df['Kombinasyon'], df[col], xerr=df[std_col],
                color='none', edgecolor='#333333',
                linewidth=1.2, height=0.65, capsize=3)

    # Değer etiketi
    for bar, val in zip(bars, df[col]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}', va='center', ha='left', fontsize=8.5)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_xlim(ymin, ymax + 3)
    ax.axvline(x=ymin, color='gray', linewidth=0.5)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', labelsize=8.5)

# Legend
legend_elements = [
    mpatches.Patch(color='#4C72B0', label='Tek grup (A/B/C/D)'),
    mpatches.Patch(color='#55A868', label='İkili kombinasyon'),
    mpatches.Patch(color='#C44E52', label='Üçlü kombinasyon'),
    mpatches.Patch(color='#8172B2', label='Tam set (A+B+C+D)'),
]
fig.legend(handles=legend_elements, loc='lower center',
           ncol=4, bbox_to_anchor=(0.5, -0.04), fontsize=10,
           framealpha=0.9)

plt.tight_layout()
plt.savefig('data/ablation_figure.png', dpi=300, bbox_inches='tight')
plt.show()
print("Şekil kaydedildi → data/ablation_figure.png")