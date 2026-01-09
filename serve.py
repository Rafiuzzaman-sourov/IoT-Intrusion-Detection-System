from flask import Flask, request, jsonify
import numpy as np
import torch
import torch.nn as nn

app = Flask(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(10, 6),
            nn.ReLU(),
            nn.Linear(6, 3),
        )
        self.dec = nn.Sequential(
            nn.Linear(3, 6),
            nn.ReLU(),
            nn.Linear(6, 10),
        )

    def forward(self, x):
        return self.dec(self.enc(x))

# load saved model + threshold
ckpt = torch.load("ae_model.pt", map_location=DEVICE)
model = AutoEncoder().to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()
THR = float(ckpt["threshold"])

@app.get("/health")
def health():
    return jsonify({"status": "ok", "device": DEVICE, "threshold": THR})

@app.post("/predict")
def predict():
    body = request.get_json(force=True)
    feats = body.get("features")

    if not isinstance(feats, list) or len(feats) != 10:
        return jsonify({"error": "features must be a list of length 10"}), 400

    x = np.array(feats, dtype=np.float32).reshape(1, 10)
    x_t = torch.tensor(x, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        x_hat = model(x_t)
        score = torch.mean((x_hat - x_t) ** 2, dim=1).cpu().item()

    is_anomaly = bool(score >= THR)
    return jsonify({"score": score, "threshold": THR, "anomaly": is_anomaly})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
