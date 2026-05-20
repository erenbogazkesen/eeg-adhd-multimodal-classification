import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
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

TAM_SET = grup_A + grup_B + grup_C + grup_D + grup_E

# ── 3. ABLATION KOMBİNASYONLARI ────────────────────────────────
combinations = {
    "A: Zaman"         : grup_A,
    "B: Frekans"       : grup_B,
    "C: Hjorth"        : grup_C,
    "D: Korelasyon"    : grup_D,
    "E: Biyobelirteç"  : grup_E,
    "A + B"            : grup_A + grup_B,
    "A + C"            : grup_A + grup_C,
    "A + E"            : grup_A + grup_E,
    "B + C"            : grup_B + grup_C,
    "B + E"            : grup_B + grup_E,
    "C + E"            : grup_C + grup_E,
    "A + B + C"        : grup_A + grup_B + grup_C,
    "A + B + E"        : grup_A + grup_B + grup_E,
    "A + C + E"        : grup_A + grup_C + grup_E,
    "B + C + E"        : grup_B + grup_C + grup_E,
    "A + B + C + E"    : grup_A + grup_B + grup_C + grup_E,
    "A + B + C + D"    : grup_A + grup_B + grup_C + grup_D,
    "Tam (A+B+C+D+E)"  : TAM_SET,
}

# ── 4. MODEL TANIMLARI ──────────────────────────────────────────
def get_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            device='cpu'
        ),
    }

# ── 5. DEĞERLENDİRME FONKSİYONU ────────────────────────────────
def evaluate(model, feature_cols):
    cols = [c for c in feature_cols if c in df.columns]
    X    = df[cols].values
    cv   = StratifiedGroupKFold(n_splits=5)
    accs, f1s, aucs = [], [], []

    for train_idx, test_idx in cv.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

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

# ── 6. ABLATION ÇALIŞTIR ───────────────────────────────────────
all_results = []

for model_name, model in get_models().items():
    print(f"\n{'='*80}")
    print(f"Model: {model_name}")
    print(f"{'='*80}")
    print(f"{'Kombinasyon':<22} {'Accuracy':>18} {'F1':>18} {'AUC':>18}")
    print("─" * 80)

    for name, cols in combinations.items():
        import sklearn
        # Her fold için yeni model instance lazım
        models = get_models()
        m = models[model_name]
        metrics = evaluate(m, cols)
        metrics['Model']       = model_name
        metrics['Kombinasyon'] = name
        metrics['n_feature']   = len([c for c in cols if c in df.columns])
        all_results.append(metrics)
        print(f"{name:<22} {metrics['Accuracy']:>18} {metrics['F1']:>18} {metrics['AUC']:>18}")

# ── 7. KAYDET ──────────────────────────────────────────────────
results_df = pd.DataFrame(all_results)
results_df_sorted = results_df.sort_values(
    ['Model','Acc_mean'], ascending=[True, False]
).drop(columns='Acc_mean').reset_index(drop=True)

results_df_sorted.to_csv("data/model_comparison.csv", index=False)

print(f"\n{'='*80}")
print("Tamamlandı! → data/model_comparison.csv")

for model_name in results_df['Model'].unique():
    sub = results_df[results_df['Model'] == model_name].nlargest(3, 'Acc_mean')
    print(f"\n{model_name} — En iyi 3 kombinasyon:")
    print(sub[['Kombinasyon','n_feature','Accuracy','F1','AUC']].to_string(index=False))