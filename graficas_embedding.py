"""
Gráficas de la mejora 3 a partir de resultados_embedding.csv.

Genera:
    fig1_qubits_vs_variables.png   qubits físicos frente a variables lógicas
    fig2_cadena_max.png            longitud máxima de cadena por instancia
    fig3_efecto_equidad.png        qubits con y sin término de equidad

Ejecución: python graficas_embedding.py
"""
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("resultados_embedding.csv")
df = df[df["exito"]].copy()
df["instancia"] = df["n_enfermeras"].astype(str) + "x" + df["n_dias"].astype(str)
orden = (df[["instancia", "variables"]].drop_duplicates()
         .sort_values("variables")["instancia"].tolist())

completo = df[df["gamma"] > 0]
resumen = (completo.groupby(["topologia", "variables", "instancia"])
           .agg(qubits_media=("qubits", "mean"), qubits_min=("qubits", "min"),
                qubits_max=("qubits", "max"), cadena_max=("cadena_max", "mean"),
                cadena_media=("cadena_media", "mean"))
           .reset_index().sort_values("variables"))

# Figura 1: qubits físicos frente a variables lógicas (media y rango de 10 semillas)
fig, ax = plt.subplots(figsize=(7, 4.5))
for topo, g in resumen.groupby("topologia"):
    ax.plot(g["variables"], g["qubits_media"], marker="o", label=topo)
    ax.fill_between(g["variables"], g["qubits_min"], g["qubits_max"], alpha=0.2)
lim = resumen["variables"].max()
ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="1 qubit por variable")
for _, r in resumen.drop_duplicates("instancia").iterrows():
    ax.annotate(r["instancia"], (r["variables"], 0), textcoords="offset points",
                xytext=(0, 4), ha="center", fontsize=8, color="gray")
ax.set_xlabel("Variables lógicas del QUBO")
ax.set_ylabel("Qubits físicos usados")
ax.set_title("Coste del embedding (modelo completo, γ = 0.3)")
ax.legend()
fig.tight_layout()
fig.savefig("fig1_qubits_vs_variables.png", dpi=200)

# Figura 2: longitud máxima de cadena por instancia y topología
pivot = resumen.pivot(index="instancia", columns="topologia", values="cadena_max").reindex(orden)
ax = pivot.plot(kind="bar", figsize=(7, 4.5), rot=0)
ax.set_xlabel("Instancia (enfermeras x días)")
ax.set_ylabel("Longitud máxima de cadena (media de 10 semillas)")
ax.set_title("Cadenas más largas según el tamaño")
plt.tight_layout()
plt.savefig("fig2_cadena_max.png", dpi=200)

# Figura 3: efecto del término de equidad en Pegasus
pegasus = df[df["topologia"].str.startswith("Pegasus")]
equidad = (pegasus.groupby(["instancia", "gamma"])["qubits"].mean()
           .unstack("gamma").reindex(orden))
equidad.columns = [f"γ = {c:g}" + (" (sin equidad)" if c == 0 else "") for c in equidad.columns]
ax = equidad.plot(kind="bar", figsize=(7, 4.5), rot=0)
ax.set_xlabel("Instancia (enfermeras x días)")
ax.set_ylabel("Qubits físicos usados (media)")
ax.set_title("El término de equidad encarece el embedding (Pegasus P16)")
plt.tight_layout()
plt.savefig("fig3_efecto_equidad.png", dpi=200)

print(resumen.round(2).to_string(index=False))
print("\nGuardadas fig1_qubits_vs_variables.png, fig2_cadena_max.png y fig3_efecto_equidad.png")
