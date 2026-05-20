import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── 1. VERİYİ OKU ──────────────────────────────────────────────
df = pd.read_csv("data/features.csv")

le     = LabelEncoder()
y      = le.fit_transform(df['label'])
groups = df['subject'].values

CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4',
            'O1','O2','F7','F8','T7','T8','P7','P8','Fz','Cz','Pz']

grup_A = [f'{ch}_{s}' for ch in CHANNELS
          for s in ['mean','std','skew','kurtosis']]
grup_B = [f'{ch}_{b}' for ch in CHANNELS
          for b in ['delta','theta','alpha','beta']]
grup_C = [f'{ch}_{h}' for ch in CHANNELS
          for h in ['hjorth_activity','hjorth_mobility','hjorth_complexity']]
grup_D = ['corr_F3_F4','corr_C3_C4','corr_P3_P4',
          'corr_O1_O2','corr_T7_T8','corr_Fp1_Fp2']
grup_E = ([f'{ch}_theta_beta_ratio' for ch in CHANNELS] +
          [f'{ch}_higuchi_fd'       for ch in CHANNELS] +
          ['asym_F3_F4','asym_C3_C4','asym_P3_P4',
           'asym_O1_O2','asym_T7_T8','asym_Fp1_Fp2'])

TAM_SET = grup_A + grup_B + grup_C + grup_D + grup_E
feature_cols = [c for c in TAM_SET if c in df.columns]
X = df[feature_cols].values

# ── 2. EN İYİ FOLD'U BUL VE MODELİ EĞİT ───────────────────────
print("Model eğitiliyor...")
cv = StratifiedGroupKFold(n_splits=5)
best_auc   = 0
best_model = None
best_test_idx = None

for train_idx, test_idx in cv.split(X, y, groups):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=42,
        n_jobs=-1, verbosity=0, device='cpu'
    )
    model.fit(X_train, y_train)

    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    if auc > best_auc:
        best_auc      = auc
        best_model    = model
        best_test_idx = test_idx

print(f"En iyi fold AUC: {best_auc:.4f}")

# ── 3. SHAP DEĞERLERİNİ HESAPLA ────────────────────────────────
print("SHAP değerleri hesaplanıyor...")
X_test_best = X[best_test_idx]

explainer   = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test_best)

# SHAP array'i: (n_samples, n_features)
# XGBoost binary: pozitif sınıf (ADHD=0 veya 1) için değerler
if isinstance(shap_values, list):
    shap_vals = shap_values[1]
else:
    shap_vals = shap_values

# ── 4. FEATURE GRUBU BAZINDA SHAP ÖZETİ ───────────────────────
print("\nFeature grubu bazında ortalama |SHAP| değerleri:")
print("─" * 45)

grup_labels = {
    'A: Zaman'        : grup_A,
    'B: Frekans'      : grup_B,
    'C: Hjorth'       : grup_C,
    'D: Korelasyon'   : grup_D,
    'E: Biyobelirteç' : grup_E,
}

grup_importance = {}
for gname, gcols in grup_labels.items():
    valid = [c for c in gcols if c in feature_cols]
    idxs  = [feature_cols.index(c) for c in valid]
    mean_shap = np.abs(shap_vals[:, idxs]).mean()
    grup_importance[gname] = mean_shap
    print(f"  {gname:<20} : {mean_shap:.4f}")

# ── 5. EN ÖNEMLİ 20 FEATURE ────────────────────────────────────
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
top20_idx     = np.argsort(mean_abs_shap)[::-1][:20]
top20_names   = [feature_cols[i] for i in top20_idx]
top20_vals    = mean_abs_shap[top20_idx]

# Feature hangi gruba ait?
def get_group(fname):
    if fname in grup_A: return 'A'
    if fname in grup_B: return 'B'
    if fname in grup_C: return 'C'
    if fname in grup_D: return 'D'
    if fname in grup_E: return 'E'
    return 'X'

group_colors = {'A':'#4C72B0','B':'#55A868','C':'#C44E52',
                'D':'#8172B2','E':'#CCB974'}

# ── 6. VİZÜELLEŞTİRME ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('SHAP Feature Importance Analysis\nEEG-Based ADHD Classification',
             fontsize=14, fontweight='bold')

# Sol: Grup bazında önem
ax1 = axes[0]
gnames = list(grup_importance.keys())
gvals  = list(grup_importance.values())
gcols  = ['#4C72B0','#55A868','#C44E52','#8172B2','#CCB974']
bars   = ax1.barh(gnames, gvals, color=gcols, edgecolor='white', height=0.6)
for bar, val in zip(bars, gvals):
    ax1.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=9)
ax1.set_xlabel('Mean |SHAP value|', fontsize=11)
ax1.set_title('Feature group importance', fontsize=12)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.grid(axis='x', alpha=0.3, linestyle='--')

# Sağ: Top 20 feature
ax2 = axes[1]
colors_top20 = [group_colors[get_group(f)] for f in top20_names]

# Kısa isim
def shorten(name):
    return name.replace('hjorth_','hj_').replace('theta_beta_ratio','TBR').replace('higuchi_fd','HFD')

short_names = [shorten(n) for n in top20_names]
bars2 = ax2.barh(short_names[::-1], top20_vals[::-1],
                  color=colors_top20[::-1], edgecolor='white', height=0.7)
for bar, val in zip(bars2, top20_vals[::-1]):
    ax2.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=8)
ax2.set_xlabel('Mean |SHAP value|', fontsize=11)
ax2.set_title('Top 20 individual features', fontsize=12)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.grid(axis='x', alpha=0.3, linestyle='--')

# Legend
legend_patches = [
    mpatches.Patch(color='#4C72B0', label='A: Zaman'),
    mpatches.Patch(color='#55A868', label='B: Frekans'),
    mpatches.Patch(color='#C44E52', label='C: Hjorth'),
    mpatches.Patch(color='#8172B2', label='D: Korelasyon'),
    mpatches.Patch(color='#CCB974', label='E: Biyobelirteç'),
]
fig.legend(handles=legend_patches, loc='lower center', ncol=5,
           bbox_to_anchor=(0.5, -0.04), fontsize=10)

plt.tight_layout()
plt.savefig('data/shap_importance.png', dpi=300, bbox_inches='tight')
plt.show()
print("\nSHAP figürü kaydedildi → data/shap_importance.png")

# ── 7. SONUÇLARI KAYDET ────────────────────────────────────────
shap_df = pd.DataFrame({
    'feature'    : top20_names,
    'group'      : [get_group(f) for f in top20_names],
    'mean_shap'  : top20_vals
})
shap_df.to_csv('data/shap_top20.csv', index=False)
print("Top 20 SHAP → data/shap_top20.csv")

print("\nEn önemli 5 feature:")
for i, (name, val) in enumerate(zip(top20_names[:5], top20_vals[:5])):
    print(f"  {i+1}. {name:<35} {val:.4f}")