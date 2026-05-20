import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── 1. VERİYİ OKU ──────────────────────────────────────────────
df = pd.read_csv("data/features.csv")

le     = LabelEncoder()
y      = le.fit_transform(df['label'])
groups = df['subject'].values

# ── 2. FEATURE GRUPLARINI TANIMLA ──────────────────────────────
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

# ── 3. ABLATION KOMBİNASYONLARI ────────────────────────────────
combinations = {
    # Tekli
    "A: Zaman"            : grup_A,
    "B: Frekans"          : grup_B,
    "C: Hjorth"           : grup_C,
    "D: Korelasyon"       : grup_D,
    "E: Biyobelirteç"     : grup_E,
    # İkili
    "A + B"               : grup_A + grup_B,
    "A + C"               : grup_A + grup_C,
    "A + E"               : grup_A + grup_E,
    "B + C"               : grup_B + grup_C,
    "B + E"               : grup_B + grup_E,
    "C + E"               : grup_C + grup_E,
    # Üçlü
    "A + B + C"           : grup_A + grup_B + grup_C,
    "A + B + E"           : grup_A + grup_B + grup_E,
    "A + C + E"           : grup_A + grup_C + grup_E,
    "B + C + E"           : grup_B + grup_C + grup_E,
    # Dörtlü
    "A + B + C + E"       : grup_A + grup_B + grup_C + grup_E,
    "A + B + C + D"       : grup_A + grup_B + grup_C + grup_D,
    # Tam
    "A+B+C+D+E (Tam)"     : grup_A + grup_B + grup_C + grup_D + grup_E,
}

# ── 4. DEĞERLENDİRME FONKSİYONU ────────────────────────────────
def evaluate(feature_cols, n_estimators=100):
    cols = [c for c in feature_cols if c in df.columns]
    X    = df[cols].values
    cv   = StratifiedGroupKFold(n_splits=5)
    accs, f1s, aucs = [], [], []

    for train_idx, test_idx in cv.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accs.append(accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred, average='macro'))
        aucs.append(roc_auc_score(y_test, y_prob))

    return {
        'Accuracy' : f"{np.mean(accs)*100:.2f} ± {np.std(accs)*100:.2f}",
        'F1'       : f"{np.mean(f1s)*100:.2f} ± {np.std(f1s)*100:.2f}",
        'AUC'      : f"{np.mean(aucs)*100:.2f} ± {np.std(aucs)*100:.2f}",
        'Acc_mean' : np.mean(accs),
    }

# ── 5. ABLATION STUDY ÇALIŞTIR ─────────────────────────────────
print("Ablation study başladı...")
print(f"Toplam {len(combinations)} kombinasyon × 5 fold = {len(combinations)*5} model\n")
print(f"{'Kombinasyon':<22} {'Accuracy':>18} {'F1':>18} {'AUC':>18}")
print("─" * 80)

results = []
for i, (name, cols) in enumerate(combinations.items()):
    metrics          = evaluate(cols)
    metrics['Kombinasyon'] = name
    metrics['n_feature']   = len([c for c in cols if c in df.columns])
    results.append(metrics)
    print(f"{name:<22} {metrics['Accuracy']:>18} {metrics['F1']:>18} {metrics['AUC']:>18}")

# ── 6. KAYDET VE ÖZET ──────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Acc_mean', ascending=False).reset_index(drop=True)
results_df = results_df.drop(columns='Acc_mean')
results_df.to_csv("data/ablation_results.csv", index=False)

print("\n" + "─" * 80)
print("Tamamlandı! → data/ablation_results.csv")
print("\nEn iyi 5 kombinasyon:")
print(results_df[['Kombinasyon','n_feature','Accuracy','F1','AUC']].head(5).to_string(index=False))