from scipy.integrate import solve_ivp
import numpy as np


parameters = {
    "alpha": 0.01,  # taux de mort des neurones
    "beta": 0.02,   # activation des cellules T
    "gamma": 0.03,  # disparition des cellules T
    "k1": 0.001     # interaction T/N
}
def system(t, y, alpha, beta, gamma, k1):
    N, T = y
    dNdt = -alpha * N - k1 * T * N
    dTdt = beta * N - gamma * T
    return [dNdt, dTdt]


y0 = [1000, 10]                  # N0 = 1000 neurones, T0 = 10 cellules T
t_span = (0, 50)                 # de t=0 à t=50
t_eval = np.linspace(0, 50, 200) # points d’évaluation


importance = {}

for name in parameters:
 
    original_value = parameters[name]
 
    parameters[name] = original_value * 1.2
    

    sol = solve_ivp(
        fun=lambda t, y: system(t, y, **parameters),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval
    )
    
    # récupérer le nombre final de neurones
    final_neurons = sol.y[0][-1]
    importance[name] = final_neurons
    
    # remettre la valeur originale
    parameters[name] = original_value

# --------------------------
# 5️⃣ Afficher les résultats
# --------------------------
print("Classement de l'impact des paramètres (nombre final de neurones):")
for param, value in sorted(importance.items(), key=lambda x: x[1]):
    print(f"{param}: {value:.2f}")