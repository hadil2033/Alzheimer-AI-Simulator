import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# parameters
r = 0.4      # neuron growth
K = 1.0      # carrying capacity

a = 0.6      # inflammation damage
b = 0.5      # T cell damage

c = 0.5      # T cells increase inflammation
d = 0.3      # inflammation decay

p = 0.4      # inflammation activates T cells
q = 0.3      # T cell decay

# model
def model(y, t):

    N, I, T = y

    dNdt = r*N*(1 - N/K) - a*I*N - b*T*N
    dIdt = c*T - d*I
    dTdt = p*I - q*T

    return [dNdt, dIdt, dTdt]


# initial values
N0 = 100
I0 = 0.3
T0 = 0.3

y0 = [N0, I0, T0]

# time
t = np.linspace(0,50,1000)

# solve
sol = odeint(model, y0, t)

N = sol[:,0]
I = sol[:,1]
T = sol[:,2]

# plot
plt.figure(figsize=(10,6))

plt.plot(t,N,label="Neurons (N)")
plt.plot(t,I,label="Inflammation (I)")
plt.plot(t,T,label="T cells (T)")

plt.xlabel("Time")
plt.ylabel("Population / Activity")
plt.title("Neuron-Immune Interaction Simulation")

plt.legend()
plt.grid()

plt.show()