import numpy as np
import torch
import torch.nn as nn

# fake normal data
X = np.random.normal(0, 1, (500, 10))
X = torch.tensor(X, dtype=torch.float32)

class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(10, 3)
        self.dec = nn.Linear(3, 10)

    def forward(self, x):
        return self.dec(self.enc(x))

model = AutoEncoder()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# train
for i in range(200):
    opt.zero_grad()
    out = model(X)
    loss = loss_fn(out, X)
    loss.backward()
    opt.step()

print("Training done")

# test normal vs attack
normal = torch.tensor(np.random.normal(0, 1, (1, 10)), dtype=torch.float32)
attack = torch.tensor(np.random.normal(4, 1, (1, 10)), dtype=torch.float32)

n_loss = loss_fn(model(normal), normal).item()
a_loss = loss_fn(model(attack), attack).item()

print("Normal score:", n_loss)
print("Attack score:", a_loss)
