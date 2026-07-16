import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import os
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# ── Config ────────────────────────────────────────────────────────
SEQ_LEN     = 300
BATCH_SIZE  = 32
EPOCHS      = 20
LR          = 1e-3
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.3
STRIDE      = 600
DEVICE      = torch.device('cpu')

INPUT_COLS = [
    'sxr_flux', 'hxr_flux',
    'sxr_deriv1', 'hxr_deriv1',
    'sxr_log', 'hxr_log',
    'hxr_sxr_ratio',
    'sxr_mean_60', 'hxr_mean_60',
    'sxr_std_60',  'hxr_std_60',
]

LABEL_COLS = ['label_1h', 'label_6h', 'label_24h']

print(f"Using device: {DEVICE}")

# ── Dataset ───────────────────────────────────────────────────────
class SolarFlareDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_sequences(df, seq_len, stride):
    X_arr = df[INPUT_COLS].values.astype(np.float32)
    y_arr = df[LABEL_COLS].values.astype(np.float32)
    X_seqs, y_seqs = [], []
    indices = range(seq_len, len(df), stride)
    total = len(indices)
    for i, end in enumerate(indices):
        if i % 500 == 0:
            print(f"  Building sequences {i}/{total}...")
        X_seqs.append(X_arr[end-seq_len:end])
        y_seqs.append(y_arr[end])
    return np.array(X_seqs), np.array(y_seqs)


# ── Model ─────────────────────────────────────────────────────────
class SolarFlareLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        self.attention = nn.Linear(hidden_size, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
            nn.Sigmoid()
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (attn_weights * lstm_out).sum(dim=1)
        return self.head(context)


# ── Training ──────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def val_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            total_loss += loss.item()
            all_preds.append(preds.numpy())
            all_labels.append(y_batch.numpy())
    all_preds  = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    return total_loss / len(loader), all_preds, all_labels


if __name__ == '__main__':
    print("Loading forecast features...")
    df = pd.read_parquet('data/features/forecast_features.parquet')
    print(f"Shape: {df.shape}")

    df[INPUT_COLS] = df[INPUT_COLS].fillna(0)
    df[LABEL_COLS] = df[LABEL_COLS].fillna(0)

    # Normalize
    means = df[INPUT_COLS].mean()
    stds  = df[INPUT_COLS].std().replace(0, 1)
    df[INPUT_COLS] = (df[INPUT_COLS] - means) / stds
    joblib.dump({'means': means, 'stds': stds},
                'models_registry/lstm_norm_stats.pkl')

    # Split
    split_idx = int(len(df) * 0.8)
    train_df  = df.iloc[:split_idx]
    test_df   = df.iloc[split_idx:]
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    print("\nBuilding training sequences...")
    X_train, y_train = make_sequences(train_df, SEQ_LEN, STRIDE)
    print(f"Train sequences: {X_train.shape}")

    print("\nBuilding test sequences...")
    X_test, y_test = make_sequences(test_df, SEQ_LEN, STRIDE)
    print(f"Test sequences: {X_test.shape}")

    train_loader = DataLoader(SolarFlareDataset(X_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader  = DataLoader(SolarFlareDataset(X_test, y_test),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = SolarFlareLSTM(
        input_size=len(INPUT_COLS),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    pos_weight = torch.tensor([
        (y_train[:,0]==0).sum() / max((y_train[:,0]==1).sum(), 1),
        (y_train[:,1]==0).sum() / max((y_train[:,1]==1).sum(), 1),
        (y_train[:,2]==0).sum() / max((y_train[:,2]==1).sum(), 1),
    ])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, patience=3, factor=0.5)

    print("\nStarting training...")
    best_val_loss = float('inf')
    best_epoch    = 0

    os.makedirs('models_registry', exist_ok=True)

    for epoch in range(1, EPOCHS+1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_preds, val_labels = val_epoch(model, test_loader, criterion)
        scheduler.step(val_loss)

        pr_1h  = average_precision_score(val_labels[:,0], val_preds[:,0])
        pr_6h  = average_precision_score(val_labels[:,1], val_preds[:,1])
        pr_24h = average_precision_score(val_labels[:,2], val_preds[:,2])

        print(f"Epoch {epoch:02d} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | "
              f"PR 1h:{pr_1h:.3f} 6h:{pr_6h:.3f} 24h:{pr_24h:.3f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            torch.save({
                'model_state': model.state_dict(),
                'input_cols':  INPUT_COLS,
                'hidden_size': HIDDEN_SIZE,
                'num_layers':  NUM_LAYERS,
                'dropout':     DROPOUT,
                'seq_len':     SEQ_LEN,
            }, 'models_registry/lstm_forecast_v1.pt')
            print(f"  ✓ Saved best model (epoch {epoch})")

        if epoch - best_epoch >= 5:
            print("Early stopping.")
            break

    # Final evaluation
    print("\n--- Final Evaluation ---")
    checkpoint = torch.load('models_registry/lstm_forecast_v1.pt')
    model.load_state_dict(checkpoint['model_state'])
    _, val_preds, val_labels = val_epoch(model, test_loader, criterion)

    for i, horizon in enumerate(['1h', '6h', '24h']):
        pr  = average_precision_score(val_labels[:,i], val_preds[:,i])
        roc = roc_auc_score(val_labels[:,i], val_preds[:,i])
        y_pred_bin = (val_preds[:,i] >= 0.5).astype(int)
        print(f"\n{horizon} forecast — PR-AUC: {pr:.4f} | ROC-AUC: {roc:.4f}")
        print(classification_report(val_labels[:,i], y_pred_bin,
              target_names=['No Flare','Flare'], zero_division=0))

    print("\nDone. Model saved to models_registry/lstm_forecast_v1.pt")