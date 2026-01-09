from flask import Flask, request, jsonify
import numpy as np
import torch
import torch.nn as nn
import joblib

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
app = Flask(__name__)

# Load scaler + feature columns
meta = joblib.load("real_scaler.joblib")
scaler = meta["scaler"]
FEATURE_COLS = meta["feature_cols"]
IN_DIM = len(FEATURE_COLS)

# Load threshold (robust or percentile)
thr_obj = joblib.load("threshold.joblib")
THR = float(thr_obj["threshold"])

class AutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        h = max(4, in_dim // 2)
        self.enc = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, 3))
        self.dec = nn.Sequential(nn.Linear(3, h), nn.ReLU(), nn.Linear(h, in_dim))
    def forward(self, x):
        return self.dec(self.enc(x))

# Load model
ckpt = torch.load("real_ae_model.pt", map_location=DEVICE)
model = AutoEncoder(IN_DIM).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()

@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": DEVICE,
        "threshold": THR,
        "feature_cols": FEATURE_COLS
    })

@app.post("/predict")
def predict():
    body = request.get_json(force=True)
    feats = body.get("features")
    if not isinstance(feats, dict):
        return jsonify({"error": "Send JSON: {\"features\": {\"pkt_count\":..., ...}}"}), 400

    row = []
    for c in FEATURE_COLS:
        if c not in feats:
            return jsonify({"error": f"missing feature: {c}"}), 400
        row.append(float(feats[c]))

    x = np.array(row, dtype=np.float32).reshape(1, IN_DIM)
    x_s = scaler.transform(x)
    x_t = torch.tensor(x_s, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        x_hat = model(x_t)
        score = torch.mean((x_hat - x_t) ** 2, dim=1).cpu().item()

    return jsonify({"score": score, "threshold": THR, "anomaly": bool(score >= THR)})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5003, debug=True)
