import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

meta = joblib.load("real_scaler.joblib")
scaler = meta["scaler"]
FEATURE_COLS = meta["feature_cols"]
IN_DIM = len(FEATURE_COLS)

class AutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        h = max(4, in_dim // 2)
        self.enc = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, 3))
        self.dec = nn.Sequential(nn.Linear(3, h), nn.ReLU(), nn.Linear(h, in_dim))
    def forward(self, x):
        return self.dec(self.enc(x))

ckpt = torch.load("real_ae_model.pt", map_location=DEVICE)
model = AutoEncoder(IN_DIM).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()

def scores(csv_path):
    df = pd.read_csv(csv_path)
    df_feat = df.drop(columns=[c for c in ["label","pcap_file"] if c in df.columns])
    X = df_feat[FEATURE_COLS].values.astype(np.float32)
    Xs = scaler.transform(X)
    X_t = torch.tensor(Xs, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        X_hat = model(X_t)
        s = torch.mean((X_hat - X_t) ** 2, dim=1).cpu().numpy()
    return s

def main():
    s = scores("dataset/benign_dataset_no_outlier.csv")  # outlier removed benign file

    q1, q3 = np.percentile(s, [25, 75])
    iqr = q3 - q1
    med = np.median(s)

    # try few robust thresholds
    for k in [1.5, 2.0, 2.5, 3.0]:
        thr = float(med + k * iqr)
        flagged = int((s >= thr).sum())
        print(f"k={k} -> threshold={thr:.6f} | benign_flagged={flagged}/{len(s)}")

    # choose k=2.5 default (usually good)
    thr = float(med + 2.5 * iqr)
    joblib.dump({"threshold": thr}, "threshold.joblib")
    print("\n[OK] saved threshold.joblib (robust) threshold:", thr)

if __name__ == "__main__":
    main()
