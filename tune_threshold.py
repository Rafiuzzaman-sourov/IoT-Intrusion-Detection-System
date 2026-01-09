import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# load scaler + feature cols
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

def recon_scores(csv_path):
    df = pd.read_csv(csv_path)
    df_feat = df.drop(columns=[c for c in ["label","pcap_file"] if c in df.columns])
    X = df_feat[FEATURE_COLS].values.astype(np.float32)
    Xs = scaler.transform(X)
    X_t = torch.tensor(Xs, dtype=torch.float32).to(DEVICE)

    ckpt = torch.load("real_ae_model.pt", map_location=DEVICE)
    model = AutoEncoder(IN_DIM).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        X_hat = model(X_t)
        scores = torch.mean((X_hat - X_t) ** 2, dim=1).cpu().numpy()
    return scores

def main():
    s_normal = recon_scores("dataset/benign_dataset_no_outlier.csv")

    print("Threshold candidates (from benign data):\n")
    for pct in [95, 97, 99]:
        thr = float(np.percentile(s_normal, pct))
        flagged = int(np.sum(s_normal >= thr))
        print(f"pct={pct} -> threshold={thr:.6f} | benign_flagged={flagged}/{len(s_normal)}")

    # default: save 97% (balanced)
    thr97 = float(np.percentile(s_normal, 97))
    joblib.dump({"threshold": thr97}, "threshold.joblib")
    print("\n[OK] saved threshold.joblib with pct=97 threshold:", thr97)

if __name__ == "__main__":
    main()
