import pandas as pd
import numpy as np
from scipy import signal, stats

# ── 1. VERİYİ OKU ──────────────────────────────────────────────
df = pd.read_csv("data/adhdata.csv")

CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4',
            'O1','O2','F7','F8','T7','T8','P7','P8','Fz','Cz','Pz']
FS      = 128
WINDOW  = 256
OVERLAP = 128

print(f"Veri boyutu: {df.shape}")
print(f"Pencere: {WINDOW} sample = 2 saniye")
print(f"Overlap: {OVERLAP} sample = 1 saniye")

# ── 2. YARDIMCI FONKSİYONLAR ───────────────────────────────────
def bandpower(sig, fs, fmin, fmax):
    freqs, psd = signal.welch(sig, fs=fs, nperseg=min(256, len(sig)))
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return np.trapezoid(psd[idx], freqs[idx])

def higuchi_fd(x, kmax=5):
    L, N = [], len(x)
    for k in range(1, kmax + 1):
        Lk = []
        for m in range(1, k + 1):
            idxs = np.arange(m - 1, N, k)
            Lmk  = np.sum(np.abs(np.diff(x[idxs])))
            Lmk  = Lmk * (N - 1) / (k * len(idxs))
            Lk.append(Lmk)
        L.append(np.log(np.mean(Lk)))
    ks = np.log(1.0 / np.arange(1, kmax + 1))
    return np.polyfit(ks, L, 1)[0]

# ── 3. FEATURE EXTRACTION ───────────────────────────────────────
def extract_features(window: np.ndarray, fs: int = 128) -> dict:
    features = {}

    for i, ch in enumerate(CHANNELS):
        sig = window[:, i]

        # Grup A: Zaman domeninde istatistiksel
        features[f'{ch}_mean']     = np.mean(sig)
        features[f'{ch}_std']      = np.std(sig)
        features[f'{ch}_skew']     = stats.skew(sig)
        features[f'{ch}_kurtosis'] = stats.kurtosis(sig)

        # Grup B: Frekans domeninde band güçleri
        features[f'{ch}_delta'] = bandpower(sig, fs, 0.5, 4)
        features[f'{ch}_theta'] = bandpower(sig, fs, 4,   8)
        features[f'{ch}_alpha'] = bandpower(sig, fs, 8,  13)
        features[f'{ch}_beta']  = bandpower(sig, fs, 13, 30)

        # Grup C: Hjorth parametreleri
        diff1      = np.diff(sig)
        diff2      = np.diff(diff1)
        activity   = np.var(sig)
        mobility   = np.sqrt(np.var(diff1) / (activity + 1e-10))
        complexity = np.sqrt(np.var(diff2) / (np.var(diff1) + 1e-10)) / (mobility + 1e-10)
        features[f'{ch}_hjorth_activity']   = activity
        features[f'{ch}_hjorth_mobility']   = mobility
        features[f'{ch}_hjorth_complexity'] = complexity

        # Grup E: ADHD'ye özgü biyobelirteçler
        theta = bandpower(sig, fs, 4,  8)
        beta  = bandpower(sig, fs, 13, 30)
        features[f'{ch}_theta_beta_ratio'] = theta / (beta + 1e-10)
        features[f'{ch}_higuchi_fd']       = higuchi_fd(sig)

    # Grup D: Kanal korelasyonları
    corr_pairs = [('F3','F4'), ('C3','C4'), ('P3','P4'),
                  ('O1','O2'), ('T7','T8'), ('Fp1','Fp2')]
    for ch1, ch2 in corr_pairs:
        i1, i2 = CHANNELS.index(ch1), CHANNELS.index(ch2)
        features[f'corr_{ch1}_{ch2}'] = np.corrcoef(window[:, i1], window[:, i2])[0, 1]

    # Grup E devamı: Hemisfer asimetri indeksi
    asym_pairs = [('F3','F4'), ('C3','C4'), ('P3','P4'),
                  ('O1','O2'), ('T7','T8'), ('Fp1','Fp2')]
    for ch1, ch2 in asym_pairs:
        i1, i2 = CHANNELS.index(ch1), CHANNELS.index(ch2)
        bp1 = bandpower(window[:, i1], fs, 0.5, 30)
        bp2 = bandpower(window[:, i2], fs, 0.5, 30)
        features[f'asym_{ch1}_{ch2}'] = (bp1 - bp2) / (bp1 + bp2 + 1e-10)

    return features

# ── 4. TÜM ÖZNELERİ İŞLE ───────────────────────────────────────
all_features = []
subjects     = df['ID'].unique()
print(f"\nToplam {len(subjects)} özne işlenecek...")
print("(Higuchi hesaplaması nedeniyle ~5-10 dakika sürebilir)\n")

for idx, subj_id in enumerate(subjects):
    subj_df     = df[df['ID'] == subj_id].reset_index(drop=True)
    label       = subj_df['Class'].iloc[0]
    signal_data = subj_df[CHANNELS].values

    n_samples = len(signal_data)
    step      = WINDOW - OVERLAP
    starts    = range(0, n_samples - WINDOW + 1, step)

    for start in starts:
        window = signal_data[start:start + WINDOW]
        feat   = extract_features(window)
        feat['label']   = label
        feat['subject'] = subj_id
        all_features.append(feat)

    if (idx + 1) % 20 == 0:
        print(f"  {idx + 1}/{len(subjects)} özne tamamlandı...")

feature_df = pd.DataFrame(all_features)
feature_df.to_csv("data/features.csv", index=False)

print(f"\nTamamlandı!")
print(f"Toplam epoch sayısı  : {len(feature_df)}")
print(f"Toplam feature sayısı: {feature_df.shape[1] - 2}")
print(f"\nSınıf dağılımı:")
print(feature_df['label'].value_counts())
print(f"\nFeature grupları:")
print(f"  Grup A (zaman)        : {19 * 4} feature")
print(f"  Grup B (frekans)      : {19 * 4} feature")
print(f"  Grup C (hjorth)       : {19 * 3} feature")
print(f"  Grup D (korelasyon)   : 6 feature")
print(f"  Grup E (biyobelirteç) : {19 * 2 + 6} feature")
print(f"  Toplam                : {19*4 + 19*4 + 19*3 + 6 + 19*2 + 6} feature")
