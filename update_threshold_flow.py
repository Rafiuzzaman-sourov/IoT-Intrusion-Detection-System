import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

meta = joblib.load("flow_scaler.joblib")
scaler = meta["scaler"]
FEATURE_COLS = meta["feature_cols"]
IN_DIM = len(FEATURE_COLS)

class AutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        h = max(8, in_dim)
        self.enc = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, 4))
        self.dec = nn.Sequential(nn.Linear(4, h), nn.ReLU(), nn.Linear(h, in_dim))
    def forward(self, x):
        return self.dec(self.enc(x))

ckpt = torch.load("flow_ae_model.pt", map_location=DEVICE)
model = AutoEncoder(IN_DIM).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()

def scores_from_csv(path):
    df = pd.read_csv(path)
    df_feat = df.drop(columns=[c for c in ["label","pcap_file"] if c in df.columns])
    df_feat = df_feat[FEATURE_COLS].astype(np.float32)
    X = scaler.transform(df_feat.values)
    X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        X_hat = model(X_t)
        s = torch.mean((X_hat - X_t)**2, dim=1).cpu().numpy()
    return s

def main():
    s = scores_from_csv("dataset/flows_benign.csv")
    for pct in [99, 99.5, 99.9]:
        thr = float(np.percentile(s, pct))
        flagged = int(np.sum(s >= thr))
        print(f"pct={pct} thr={thr:.6f} benign_flagged={flagged}/{len(s)}")

    # pick 99.9 for very low false alarm
    thr = float(np.percentile(s, 99.9))
    ckpt["threshold"] = thr
    torch.save(ckpt, "flow_ae_model.pt")
    print("\n[OK] Updated flow_ae_model.pt threshold to:", thr)
    print("Restart serve_flow.py to apply.")
    
if __name__ == "__main__":
    main()
