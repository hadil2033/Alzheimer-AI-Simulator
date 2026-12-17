from scipy.integrate import solve_ivp
import numpy as np

# --------------------------
# 1️⃣ Définition des paramètres
# --------------------------
alpha = 0.01   # taux de mort des neurones
beta = 0.02    # activation des cellules T
gamma = 0.03   # taux de disparition des cellules T
k1 = 0.001     # interaction T/N

# --------------------------
# 2️⃣ Définition du système
# --------------------------
def system(t, y, alpha, beta, gamma, k1):
    N, T = y
    dNdt = -alpha * N - k1 * T * N
    dTdt = beta * N - gamma * T
    return [dNdt, dTdt]

# --------------------------
# 3️⃣ Conditions initiales et temps
# --------------------------
y0 = [1000, 10]                  # N0, T0
t_span = (0, 50)                 # de t=0 à t=50
t_eval = np.linspace(0, 50, 200) # points d'évaluation

# --------------------------
# 4️⃣ Analyse de sensibilité
# --------------------------
parameters = {
    "alpha": alpha,
    "beta": beta,
    "gamma": gamma,
    "k1": k1
}

importance = {}

for name in parameters:
    # 1️⃣ sauvegarder la valeur originale
    original = parameters[name]
    
    # 2️⃣ augmenter de 20%
    parameters[name] *= 1.2
    
    # 3️⃣ utiliser solve_ivp avec les paramètres mis à jour
    sol = solve_ivp(
        lambda t, y: system(t, y, **parameters),
        t_span, y0, t_eval=t_eval
    )
    
    # 4️⃣ récupérer le nombre final de neurones
    final_neurons = sol.y[0][-1]
    importance[name] = final_neurons
    
    # 5️⃣ remettre la valeur originale
    parameters[name] = original

# --------------------------
# 5️⃣ Afficher les résultats
# --------------------------
print("Parameter impact ranking (final neurons):")
for k, v in sorted(importance.items(), key=lambda x: x[1]):
    print(f"{k}: {v:.2f}")