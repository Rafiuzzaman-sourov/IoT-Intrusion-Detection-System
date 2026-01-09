import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import joblib

CSV_PATH = "dataset/benign_dataset.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class AutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        h = max(4, in_dim // 2)
        self.enc = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, 3))
        self.dec = nn.Sequential(nn.Linear(3, h), nn.ReLU(), nn.Linear(h, in_dim))

    def forward(self, x):
        return self.dec(self.enc(x))

def main():
    df = pd.read_csv(CSV_PATH)

    # drop non-numeric helper cols
    drop_cols = [c for c in ["label", "pcap_file"] if c in df.columns]
    df_feat = df.drop(columns=drop_cols)

    feature_cols = list(df_feat.columns)
    X = df_feat.values.astype(np.float32)

    # scale
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # train
    X_t = torch.tensor(Xs, dtype=torch.float32).to(DEVICE)

    model = AutoEncoder(in_dim=X_t.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for epoch in range(1, 301):
        opt.zero_grad()
        out = model(X_t)
        loss = loss_fn(out, X_t)
        loss.backward()
        opt.step()
        if epoch % 50 == 0:
            print(f"epoch {epoch} loss {loss.item():.6f}")

    # threshold from training scores (95th percentile)
    with torch.no_grad():
        recon = model(X_t)
        scores = torch.mean((recon - X_t) ** 2, dim=1).cpu().numpy()
    thr = float(np.percentile(scores, 95))
    print("threshold:", thr)

    # save
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, "real_scaler.joblib")
    torch.save({"state_dict": model.state_dict(), "threshold": thr, "in_dim": len(feature_cols)}, "real_ae_model.pt")
    print("[OK] saved real_ae_model.pt and real_scaler.joblib")

if __name__ == "__main__":
    main()
