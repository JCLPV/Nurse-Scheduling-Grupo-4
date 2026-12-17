"""
Mejora 3, parte con QPU: efecto de la fuerza de cadena (chain strength).

REQUIERE token de Leap (variable DWAVE_API_TOKEN) y gasta tiempo de QPU.

Para aislar el efecto de la fuerza de cadena se usa el MISMO embedding para todos
los factores de cada instancia (FixedEmbeddingComposite).

Modos (se elige al ejecutar, sin editar el archivo):
    python qpu_chain_strength.py prueba    -> 3x6, factor 1          -> resultados_qpu_prueba.csv
    python qpu_chain_strength.py completo  -> 5 instancias x 0.5..3  -> resultados_qpu.csv
    python qpu_chain_strength.py bajos     -> 5 instancias x 0.1..0.3 -> resultados_qpu_bajos.csv
"""
import csv
import sys

import minorminer
import networkx as nx
from dwave.embedding.chain_strength import uniform_torque_compensation
from dwave.samplers import SimulatedAnnealingSampler
from dwave.system import DWaveSampler, FixedEmbeddingComposite

from comun import GAMMA, LAM, aristas, build_bqm, evaluar

INSTANCIAS = [(3, 6), (3, 12), (4, 8), (4, 12), (5, 15)]
NUM_READS = 1000
MODOS = {
    "prueba": (INSTANCIAS[:1], [1], "resultados_qpu_prueba.csv"),
    "completo": (INSTANCIAS, [0.5, 1, 1.5, 2, 3], "resultados_qpu.csv"),
    "bajos": (INSTANCIAS, [0.1, 0.2, 0.3], "resultados_qpu_bajos.csv"),
}
modo = sys.argv[1] if len(sys.argv) > 1 else "prueba"
if modo not in MODOS:
    sys.exit(f"Modo desconocido '{modo}'. Usa: {', '.join(MODOS)}")
INSTANCIAS, FACTORES, SALIDA = MODOS[modo]
print(f"Modo {modo}: {len(INSTANCIAS)} instancia(s) x {len(FACTORES)} factor(es) -> {SALIDA}")

# Para elegir Advantage2: DWaveSampler(solver=dict(topology__type="zephyr"))
qpu = DWaveSampler()
chip = qpu.to_networkx_graph()  # grafo real, sin los qubits inactivos
print("QPU:", qpu.solver.name)

COLUMNAS = ["solver", "n_enfermeras", "n_dias", "factor", "chain_strength",
            "qubits", "cadena_max", "cadenas_rotas_media", "pct_validas",
            "desequilibrio_medio", "energia_min", "qpu_access_time_us"]


def resumir(sampleset, n_enf, n_dias):
    """% de lecturas válidas y desequilibrio medio, ponderado por repeticiones."""
    total = validas = deseq = 0
    for s, veces in sampleset.data(fields=["sample", "num_occurrences"]):
        m = evaluar(s, n_enf, n_dias)
        total += veces
        validas += veces * m["factible"]
        deseq += veces * m["desequilibrio"]
    return 100 * validas / total, deseq / total


with open(SALIDA, "w", newline="") as f:
    escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
    escritor.writeheader()

    for n_enf, n_dias in INSTANCIAS:
        bqm = build_bqm(n_enf, n_dias, LAM, GAMMA)

        # Referencia clásica con el mismo número de lecturas
        sa = SimulatedAnnealingSampler().sample(bqm, num_reads=NUM_READS, seed=42)
        pct, deseq = resumir(sa, n_enf, n_dias)
        escritor.writerow({"solver": "simulated annealing", "n_enfermeras": n_enf,
                           "n_dias": n_dias, "pct_validas": round(pct, 2),
                           "desequilibrio_medio": round(deseq, 3),
                           "energia_min": round(sa.first.energy, 4)})

        logico = nx.Graph(aristas(bqm))
        emb = minorminer.find_embedding(logico.edges, chip.edges, random_seed=0)
        if not emb:
            print(f"{n_enf}x{n_dias}: no se encontró embedding, se salta")
            continue
        longitudes = [len(c) for c in emb.values()]
        sampler = FixedEmbeddingComposite(qpu, emb)
        cs_ref = uniform_torque_compensation(bqm, emb)

        for factor in FACTORES:
            cs = factor * cs_ref
            ss = sampler.sample(bqm, num_reads=NUM_READS, chain_strength=cs,
                                label=f"NSP {n_enf}x{n_dias} cs x{factor}")
            pct, deseq = resumir(ss, n_enf, n_dias)
            rotas = ss.data_vectors["chain_break_fraction"]
            veces = ss.data_vectors["num_occurrences"]
            fila = {
                "solver": qpu.solver.name, "n_enfermeras": n_enf, "n_dias": n_dias,
                "factor": factor, "chain_strength": round(cs, 4),
                "qubits": sum(longitudes), "cadena_max": max(longitudes),
                "cadenas_rotas_media": round(float((rotas * veces).sum() / veces.sum()), 4),
                "pct_validas": round(pct, 2), "desequilibrio_medio": round(deseq, 3),
                "energia_min": round(ss.first.energy, 4),
                "qpu_access_time_us": ss.info["timing"]["qpu_access_time"],
            }
            escritor.writerow(fila)
            f.flush()
            print(f"{n_enf}x{n_dias} factor {factor}: cadenas rotas {fila['cadenas_rotas_media']}, "
                  f"válidas {fila['pct_validas']} %, QPU {fila['qpu_access_time_us'] / 1e6:.3f} s")

print(f"\nGuardado en {SALIDA}")
