import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Solve ODE first (simulation data)
# -----------------------------
def model(y, t, r, a, b, c, d, p, q):
    N, I, T = y
    dNdt = r*N - a*I*N - b*T*N
    dIdt = c*T - d*I
    dTdt = p*I - q*T
    return [dNdt, dIdt, dTdt]

# Initial conditions
y0 = [1.0, 0.2, 0.3]
t = np.linspace(0, 50, 500)
r, a, b, c, d, p, q = 0.5, 0.3, 0.2, 0.4, 0.3, 0.5, 0.4
sol = odeint(model, y0, t, args=(r,a,b,c,d,p,q))

# Convert to torch tensors
t_train = torch.tensor(t.reshape(-1,1), dtype=torch.float32)
y_train = torch.tensor(sol, dtype=torch.float32)

# -----------------------------
# 2️⃣ Define PINN
# -----------------------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.hidden = nn.Sequential(
            nn.Linear(1, 20),
            nn.Tanh(),
            nn.Linear(20, 20),
            nn.Tanh(),
            nn.Linear(20, 3)  # outputs N, I, T
        )
    def forward(self, t):
        return self.hidden(t)

# Instantiate model
model_nn = PINN()
optimizer = torch.optim.Adam(model_nn.parameters(), lr=0.001)
criterion = nn.MSELoss()

# -----------------------------
# 3️⃣ Training loop (simplified)
# -----------------------------
epochs = 1000
for epoch in range(epochs):
    optimizer.zero_grad()
    y_pred = model_nn(t_train)
    loss = criterion(y_pred, y_train)
    loss.backward()
    optimizer.step()
    if epoch % 200 == 0:
        print(f"Epoch {epoch}: loss={loss.item():.6f}")

# -----------------------------
# 4️⃣ Predict with PINN
# -----------------------------
y_pred = model_nn(t_train).detach().numpy()
N_pred, I_pred, T_pred = y_pred[:,0], y_pred[:,1], y_pred[:,2]

# -----------------------------
# 5️⃣ Plot results
# -----------------------------
plt.figure(figsize=(7,4))
plt.plot(t, N_pred, label="Neurons (AI)")
plt.plot(t, I_pred, label="Inflammation (AI)")
plt.plot(t, T_pred, label="T cells (AI)")
plt.plot(t, sol[:,0], 'k--', alpha=0.5, label="Neurons (ODE)")
plt.xlabel("Time")
plt.ylabel("Population / Activity")
plt.title("PINN Prediction vs ODE Simulation")
plt.legend()
plt.show()