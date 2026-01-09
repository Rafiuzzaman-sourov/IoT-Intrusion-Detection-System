import numpy as np
import torch
import torch.nn as nn

# --------- data (normal only) ----------
X = np.random.normal(0, 1, (5000, 10))
X = torch.tensor(X, dtype=torch.float32)

# --------- model ----------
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

model = AutoEncoder()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# --------- train ----------
for epoch in range(1, 201):
    opt.zero_grad()
    out = model(X)
    loss = loss_fn(out, X)
    loss.backward()
    opt.step()
    if epoch % 50 == 0:
        print(f"epoch {epoch} loss {loss.item():.6f}")

# --------- set threshold from normal scores ----------
with torch.no_grad():
    recon = model(X)
    scores = torch.mean((recon - X) ** 2, dim=1).numpy()

thr = float(np.percentile(scores, 95))  # 95% normal এর উপরে গেলে anomaly
print("Saved threshold:", thr)

# --------- save ----------
torch.save(
    {"state_dict": model.state_dict(), "threshold": thr},
    "ae_model.pt"
)
print("[OK] saved ae_model.pt")
