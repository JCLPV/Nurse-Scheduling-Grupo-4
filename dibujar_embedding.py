"""
Dibujos para explicar el embedding en la presentación (instancia 3x6).

Genera:
    fig4_grafo_logico.png   conexiones entre variables del QUBO
    fig5_embedding_chip.png las mismas variables colocadas en un trozo de chip Pegasus

Ejecución: python dibujar_embedding.py
"""
import dwave_networkx as dnx
import matplotlib.pyplot as plt
import minorminer
import networkx as nx

from comun import GAMMA, LAM, aristas, build_bqm, enfermera_y_dia

N_ENF, N_DIAS = 3, 6
bqm = build_bqm(N_ENF, N_DIAS, LAM, GAMMA)
logico = nx.Graph(aristas(bqm))

# Grafo lógico: filas = enfermeras, columnas = días
pos = {k: (enfermera_y_dia(k, N_DIAS)[1], -enfermera_y_dia(k, N_DIAS)[0]) for k in logico}
etiquetas = {k: "n{}d{}".format(*enfermera_y_dia(k, N_DIAS)) for k in logico}
plt.figure(figsize=(9, 4))
nx.draw_networkx(logico, pos=pos, labels=etiquetas, node_size=650, font_size=7,
                 node_color="#cfe2f3", edge_color="#999999", width=0.6,
                 connectionstyle="arc3,rad=0.25", arrows=True, arrowstyle="-")
plt.title(f"Grafo lógico {N_ENF}x{N_DIAS}: {logico.number_of_nodes()} variables, "
          f"{logico.number_of_edges()} interacciones")
plt.axis("off")
plt.tight_layout()
plt.savefig("fig4_grafo_logico.png", dpi=200)

# Embedding en un trozo pequeño de Pegasus para que se vea algo en la diapositiva
for m in (4, 5, 6):
    chip = dnx.pegasus_graph(m)
    emb = minorminer.find_embedding(logico.edges, chip.edges, random_seed=0)
    if emb:
        break
longitudes = [len(c) for c in emb.values()]
plt.figure(figsize=(8, 8))
dnx.draw_pegasus_embedding(chip, emb, node_size=12, width=0.4,
                           unused_color=(0.85, 0.85, 0.85, 1.0))
plt.title(f"Embedding {N_ENF}x{N_DIAS} en Pegasus P{m}: {sum(longitudes)} qubits, "
          f"cadena máx. {max(longitudes)}")
plt.tight_layout()
plt.savefig("fig5_embedding_chip.png", dpi=200)
print("Guardadas fig4_grafo_logico.png y fig5_embedding_chip.png")
