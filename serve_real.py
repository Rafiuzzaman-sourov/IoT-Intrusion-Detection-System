from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

app = Flask(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load a sample CSV to detect feature columns
SAMPLE_CSV = "real_features.csv"
df = pd.read_csv(SAMPLE_CSV)
FEATURE_COLS = list(df.columns)
IN_DIM = len(FEATURE_COLS)

class AutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, max(4, in_dim//2)),
            nn.ReLU(),
            nn.Linear(max(4, in_dim//2), 3),
        )
        self.dec = nn.Sequential(
            nn.Linear(3, max(4, in_dim//2)),
            nn.ReLU(),
            nn.Linear(max(4, in_dim//2), in_dim),
        )

    def forward(self, x):
        return self.dec(self.enc(x))

# if you trained a real model later, load it here.
# for now, we will just load your old model if exists (may mismatch dims)
model = AutoEncoder(IN_DIM).to(DEVICE)
model.eval()

THR = 1.0  # simple default threshold for now

@app.get("/health")
def health():
    return jsonify({"status": "ok", "device": DEVICE, "in_dim": IN_DIM, "feature_cols": FEATURE_COLS})

@app.post("/predict")
def predict():
    body = request.get_json(force=True)
    feats = body.get("features")

    if not isinstance(feats, dict):
        return jsonify({"error": "features must be a JSON object like {col:value, ...}"}), 400

    # ensure all features exist
    row = []
    for c in FEATURE_COLS:
        if c not in feats:
            return jsonify({"error": f"missing feature: {c}"}), 400
        row.append(float(feats[c]))

    x = np.array(row, dtype=np.float32).reshape(1, IN_DIM)
    x_t = torch.tensor(x, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        x_hat = model(x_t)
        score = torch.mean((x_hat - x_t) ** 2, dim=1).cpu().item()

    return jsonify({"score": score, "threshold": THR, "anomaly": bool(score >= THR)})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
