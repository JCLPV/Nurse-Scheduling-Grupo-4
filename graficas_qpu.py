"""
Gráfica de la mejora 3 con QPU, a partir de resultados_qpu.csv
(y de resultados_qpu_bajos.csv si existe: se juntan en la misma gráfica).

Genera fig6_qpu_chain_strength.png:
    izquierda: % de lecturas válidas frente al factor de fuerza de cadena
    derecha:   % de cadenas rotas frente al mismo factor

Ejecución: python graficas_qpu.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

archivos = [f for f in ("resultados_qpu_bajos.csv", "resultados_qpu.csv") if os.path.exists(f)]
df = pd.concat([pd.read_csv(f) for f in archivos], ignore_index=True)
print("Datos de:", ", ".join(archivos))
qpu = df[df["solver"] != "simulated annealing"].copy()
qpu["instancia"] = qpu["n_enfermeras"].astype(str) + "x" + qpu["n_dias"].astype(str)
qpu["variables"] = qpu["n_enfermeras"] * qpu["n_dias"]
solver = qpu["solver"].iloc[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
for (inst, n_var), g in sorted(qpu.groupby(["instancia", "variables"]), key=lambda x: x[0][1]):
    g = g.sort_values("factor")
    etiqueta = f"{inst} ({int(g['qubits'].iloc[0])} qubits)"
    ax1.plot(g["factor"], g["pct_validas"], marker="o", label=etiqueta)
    ax2.plot(g["factor"], 100 * g["cadenas_rotas_media"], marker="o", label=etiqueta)

ax1.axhline(100, color="gray", linestyle="--", linewidth=1)
ax1.text(qpu["factor"].max(), 97, "simulated annealing: 100 % en todas", ha="right", va="top", fontsize=8, color="gray")
ax1.set_xlabel("Fuerza de cadena (× valor por defecto)")
ax1.set_ylabel("% de lecturas válidas")
ax1.set_ylim(-3, 103)
ax1.set_title("Horarios válidos según la fuerza de cadena")
ax1.legend(title="Instancia")

ax2.set_xlabel("Fuerza de cadena (× valor por defecto)")
ax2.set_ylabel("% de cadenas rotas")
ax2.set_ylim(0, max(1, 100 * qpu["cadenas_rotas_media"].max() * 1.2))
ax2.set_title("Cadenas rotas según la fuerza de cadena")

fig.suptitle(f"Efecto de la fuerza de cadena en {solver} (1000 lecturas por punto)")
fig.tight_layout()
fig.savefig("fig6_qpu_chain_strength.png", dpi=200)
print("Guardada fig6_qpu_chain_strength.png")
