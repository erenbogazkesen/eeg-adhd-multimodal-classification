import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── 1. AYARLAR ─────────────────────────────────────────────────
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 64
EPOCHS     = 30
LR         = 1e-3
WINDOW     = 256
N_CHANNELS = 19

CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4',
            'O1','O2','F7','F8','T7','T8','P7','P8','Fz','Cz','Pz']

print(f"Cihaz: {DEVICE}")

# ── 2. VERİYİ OKU ──────────────────────────────────────────────
print("Veri okunuyor...")
raw = pd.read_csv("data/adhdata.csv")

le     = LabelEncoder()
labels = le.fit_transform(raw['Class'])   # ADHD=0, Control=1

# Epoch'ları oluştur: (N, 19, 256) — kanal × zaman
epochs, epoch_labels, epoch_subjects = [], [], []
step = WINDOW // 2   # %50 overlap

for subj_id in raw['ID'].unique():
    subj_df  = raw[raw['ID'] == subj_id].reset_index(drop=True)
    label    = le.transform([subj_df['Class'].iloc[0]])[0]
    sig      = subj_df[CHANNELS].values   # (N, 19)

    for start in range(0, len(sig) - WINDOW + 1, step):
        window = sig[start:start + WINDOW]         # (256, 19)
        epochs.append(window.T.astype(np.float32)) # (19, 256)
        epoch_labels.append(label)
        epoch_subjects.append(subj_id)

X       = np.array(epochs)           # (n_epoch, 19, 256)
y       = np.array(epoch_labels)
groups  = np.array(epoch_subjects)

print(f"Epoch şekli: {X.shape}")
print(f"Sınıf dağılımı — ADHD: {(y==0).sum()}, Control: {(y==1).sum()}")

# ── 3. NORMALİZASYON ───────────────────────────────────────────
# Her epoch için kanal bazında z-score
mean = X.mean(axis=2, keepdims=True)
std  = X.std(axis=2,  keepdims=True) + 1e-8
X    = (X - mean) / std

# ── 4. DATASET ─────────────────────────────────────────────────
class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ── 5. MODEL MİMARİSİ ──────────────────────────────────────────
class EEG_CNN(nn.Module):
    def __init__(self, n_channels=19, n_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            # Blok 1 — Ham sinyaldeki düşük seviye örüntüler
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),          # 256 → 128
            nn.Dropout(0.3),

            # Blok 2 — Orta seviye ritimler
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),          # 128 → 64
            nn.Dropout(0.3),

            # Blok 3 — Yüksek seviye örüntüler
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2),          # 64 → 32
            nn.Dropout(0.3),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # (batch, 256, 32) → (batch, 256, 1)
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ── 6. EĞİTİM FONKSİYONU ───────────────────────────────────────
def train_fold(model, train_loader, val_loader):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    best_auc  = 0
    best_state = None

    for epoch in range(EPOCHS):
        # Eğitim
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation AUC ile en iyi modeli sakla
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                probs = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(yb.numpy())

        auc = roc_auc_score(all_labels, all_probs)
        if auc > best_auc:
            best_auc   = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    return best_state

# ── 7. 5-FOLD CROSS VALIDATION ─────────────────────────────────
print("\n1D-CNN eğitimi başladı...")
print(f"{'Fold':<6} {'Accuracy':>10} {'F1':>10} {'AUC':>10}")
print("─" * 40)

cv   = StratifiedGroupKFold(n_splits=5)
accs, f1s, aucs = [], [], []

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_loader = DataLoader(
        EEGDataset(X_train, y_train),
        batch_size=BATCH_SIZE, shuffle=True,  num_workers=0
    )
    val_loader = DataLoader(
        EEGDataset(X_test, y_test),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model = EEG_CNN().to(DEVICE)
    best_state = train_fold(model, train_loader, val_loader)
    model.load_state_dict(best_state)

    # Test metrikleri
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(DEVICE)
            out   = model(xb)
            preds = out.argmax(dim=1).cpu().numpy()
            probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(yb.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average='macro')
    auc = roc_auc_score(all_labels, all_probs)

    accs.append(acc)
    f1s.append(f1)
    aucs.append(auc)

    print(f"Fold {fold+1}  {acc*100:>9.2f}%  {f1*100:>9.2f}%  {auc*100:>9.2f}%")

print("─" * 40)
print(f"{'Ortalama':<6} {np.mean(accs)*100:>9.2f}%  "
      f"{np.mean(f1s)*100:>9.2f}%  {np.mean(aucs)*100:>9.2f}%")
print(f"{'Std':<6} {np.std(accs)*100:>9.2f}%  "
      f"{np.std(f1s)*100:>9.2f}%  {np.std(aucs)*100:>9.2f}%")

# Son modeli kaydet
torch.save(best_state, "data/cnn_best_model.pt")
print("\nModel kaydedildi → data/cnn_best_model.pt")