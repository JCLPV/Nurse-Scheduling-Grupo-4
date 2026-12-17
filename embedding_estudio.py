"""
Mejora 3, parte sin QPU: cuantos qubits fisicos y que cadenas hacen falta para
meter el QUBO en el chip de D-Wave, segun el tamano de la instancia.

No necesita token de Leap: usa los grafos ideales de los chips.
    Pegasus P16 -> D-Wave Advantage
    Zephyr Z12  -> D-Wave Advantage2

Se repite con gamma = 0.3 (modelo completo) y gamma = 0 (sin termino de equidad)
para ver cuanto complica el embedding la restriccion blanda.

Salida: resultados_embedding.csv
Ejecucion: python embedding_estudio.py   (tarda unos minutos)
"""
import csv
import time

import dwave_networkx as dnx
import minorminer
import networkx as nx
from dwave.embedding import is_valid_embedding

from comun import LAM, aristas, build_bqm

INSTANCIAS = [(3, 6), (3, 12), (4, 8), (4, 12), (5, 15)]
GAMMAS = [0.3, 0.0]
SEMILLAS = range(10)
TOPOLOGIAS = {
    "Pegasus P16 (Advantage)": dnx.pegasus_graph(16),
    "Zephyr Z12 (Advantage2)": dnx.zephyr_graph(12),
}
SALIDA = "resultados_embedding.csv"

COLUMNAS = ["topologia", "n_enfermeras", "n_dias", "gamma", "semilla",
            "variables", "interacciones", "grado_max", "exito",
            "qubits", "cadena_media", "cadena_max", "segundos"]


def main():
    for nombre, chip in TOPOLOGIAS.items():
        print(f"{nombre}: {chip.number_of_nodes()} qubits, {chip.number_of_edges()} acopladores")

    with open(SALIDA, "w", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()

        for nombre, chip in TOPOLOGIAS.items():
            for n_enf, n_dias in INSTANCIAS:
                for gamma in GAMMAS:
                    bqm = build_bqm(n_enf, n_dias, LAM, gamma)
                    logico = nx.Graph(aristas(bqm))
                    grado_max = max(dict(logico.degree()).values())

                    for semilla in SEMILLAS:
                        t0 = time.perf_counter()
                        emb = minorminer.find_embedding(
                            logico.edges, chip.edges, random_seed=semilla, timeout=60)
                        segundos = time.perf_counter() - t0

                        exito = bool(emb) and is_valid_embedding(emb, logico, chip)
                        longitudes = [len(c) for c in emb.values()] if exito else []
                        fila = {
                            "topologia": nombre, "n_enfermeras": n_enf, "n_dias": n_dias,
                            "gamma": gamma, "semilla": semilla,
                            "variables": logico.number_of_nodes(),
                            "interacciones": logico.number_of_edges(),
                            "grado_max": grado_max, "exito": exito,
                            "qubits": sum(longitudes) if exito else "",
                            "cadena_media": round(sum(longitudes) / len(longitudes), 3) if exito else "",
                            "cadena_max": max(longitudes) if exito else "",
                            "segundos": round(segundos, 3),
                        }
                        escritor.writerow(fila)
                        f.flush()
                        print(f"{nombre[:11]} {n_enf}x{n_dias} gamma={gamma} semilla={semilla}: "
                              f"qubits={fila['qubits']} cadena_max={fila['cadena_max']} "
                              f"({segundos:.1f} s)")

    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
