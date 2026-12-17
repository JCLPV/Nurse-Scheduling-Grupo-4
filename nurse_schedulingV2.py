import dimod
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dwave.samplers import SimulatedAnnealingSampler


# =====================================================
# 1. PARAMETROS DEL MODELO
# =====================================================

a = 3.5       # Penalizacion dias consecutivos
W = 1         # Exactamente una enfermera por dia

n_enfermeras = 3  
n_dias = 6
#n_enfermeras = 5 
#n_dias = 15

# =====================================================
# 2. PENALIZACIONES LAMBDA & GAMMA
# =====================================================

LAMBDAS = [0.5, 1, 1.3, 2, 3, 5] #penalizacion de cobertura
GAMMAS = [0, 0.1, 0.3, 0.6, 1]   #penalizacion de equidad

# =====================================================
# 3. CONSTRUIR MODELO QUBO
# =====================================================

def build_bqm(n_enfermeras, n_dias, lam, gamma):

    """
    Modelo QUBO de planificacion de turnos de enfermeria.

    Variable:
        k = n * n_dias + d

    Restricciones:
        1. No trabajar dias consecutivos.
        2. Exactamente una enfermera por dia.
        3. Reparto equitativo de turnos.
    """

    # Crear modelo BQM binario
    bqm = dimod.BinaryQuadraticModel.empty(dimod.BINARY)

    # -------------------------------------------------
    # VARIABLES
    # -------------------------------------------------

    for n in range(n_enfermeras):

        for d in range(n_dias):

            k = n * n_dias + d
            
            bqm.add_variable(k, 0.0)

    # -------------------------------------------------
    # RESTRICCION 1: DIAS CONSECUTIVOS
    # -------------------------------------------------

    for n in range(n_enfermeras):

        for d in range(n_dias - 1):

            k1 = n * n_dias + d
            k2 = n * n_dias + d + 1

            bqm.add_interaction(k1, k2, a)

    # -------------------------------------------------
    # RESTRICCION 2: COBERTURA DIARIA
    # -------------------------------------------------

    # lam * (sum(q) - W)^2

    for d in range(n_dias):

        variables = [
            n * n_dias + d
            for n in range(n_enfermeras)
        ]

        bqm.offset += lam * W**2

        for k in variables:
            bqm.add_variable(k, lam * (1 - 2 * W))

        for i in range(len(variables)):
            for j in range(i + 1, len(variables)):

                bqm.add_interaction(
                    variables[i],
                    variables[j],
                    2 * lam
                )

    # -------------------------------------------------
    # RESTRICCION 3: EQUIDAD ENTRE ENFERMERAS
    # -------------------------------------------------

    F = n_dias / n_enfermeras

    for n in range(n_enfermeras):

        variables = [
            n * n_dias + d
            for d in range(n_dias)
        ]

        bqm.offset += gamma * F**2

        for k in variables:

            bqm.add_variable(
                k,
                gamma * (1 - 2 * F)
            )

        for i in range(len(variables)):
            for j in range(i + 1, len(variables)):

                bqm.add_interaction(
                    variables[i],
                    variables[j],
                    2 * gamma
                )

    return bqm


# =====================================================
# 4. EVALUAR SOLUCION
# =====================================================

def evaluar(solucion, n_enfermeras, n_dias):

    """
    Evalua una solucion y comprueba las restricciones.
    """

    # Turnos por enfermera
    turnos_enfermeras = []

    for n in range(n_enfermeras):

        total = sum(
            solucion[n * n_dias + d]
            for d in range(n_dias)
        )

        turnos_enfermeras.append(int(total))


    # Cobertura diaria
    cobertura_dias = []

    for d in range(n_dias):

        total = sum(
            solucion[n * n_dias + d]
            for n in range(n_enfermeras)
        )

        cobertura_dias.append(int(total))


    # Dias consecutivos
    consecutivos = 0

    for n in range(n_enfermeras):

        for d in range(n_dias - 1):

            k1 = n * n_dias + d
            k2 = n * n_dias + d + 1

            consecutivos += (
                solucion[k1] * solucion[k2]
            )


    # Desequilibrio de carga
    F = n_dias / n_enfermeras

    desequilibrio = sum(
        (total - F)**2
        for total in turnos_enfermeras
    )


    # Comprobar restricciones
    cobertura_ok = all(
        total == W
        for total in cobertura_dias
    )


    consecutivos_ok = consecutivos == 0


    return {
        "turnos_enfermeras": turnos_enfermeras,
        "cobertura_dias": cobertura_dias,
        "consecutivos": consecutivos,
        "desequilibrio": desequilibrio,
        "cobertura_ok": cobertura_ok,
        "consecutivos_ok": consecutivos_ok,
        "factible": cobertura_ok and consecutivos_ok
    }


# =====================================================
# 5. MOSTRAR CALENDARIO
# =====================================================

def mostrar_calendario(solucion, n_enfermeras, n_dias):

    print("\nCALENDARIO DE TURNOS")
    print("-" * 50)

    print("Enfermera", end="\t")

    for d in range(n_dias):
        print(f"D{d+1}", end="\t")

    print("")

    for n in range(n_enfermeras):

        print(f"E{n+1}", end="\t\t")

        for d in range(n_dias):

            k = n * n_dias + d

            print(solucion[k], end="\t")

        print()


# =====================================================
# 6. EXPERIMENTO PRINCIPAL & BARRIDO
# =====================================================
filasSA = []
filasExact = []

def main():

    print("=" * 50)
    print("PLANIFICACION DE TURNOS DE ENFERMERIA")
    print("MODELO QUBO - D-WAVE OCEAN")

    

    # ---------------------------------------------
    # CONSTRUIR MODELO
    # ---------------------------------------------
    sampler = SimulatedAnnealingSampler()   # Ejecución del Simulated
                                                # Annealing Sampler

    for lam in LAMBDAS:
            for gamma in GAMMAS:
                bqm = build_bqm(
                                    n_enfermeras,
                                    n_dias,
                                    lam,
                                    gamma
                                )
                print("=" * 60)

                print("\nVARIABLES:", len(bqm.variables))
                print("LAMBDA:", lam)
                print("GAMMA:", gamma)
                print("INTERACCIONES:", len(bqm.quadratic))
                print("ENERGIA OFFSET:", bqm.offset)
                print("")
               
                # ---------------------------------------------
                # SIMULATED ANNEALING
                # ---------------------------------------------
                
                resultado_sa = sampler.sample(  # Fija semilla aleatoria
                    bqm,
                    num_reads=1000,
                    seed=42         # Para obtener aleatoriedad, borra esta linea
                )    

                mejor_sa = resultado_sa.first

                print("\nRESULTADO SIMULATED ANNEALING")
                print("Energia:", mejor_sa.energy)

                metricas_sa = evaluar(
                    mejor_sa.sample,
                    n_enfermeras,
                    n_dias
                )

                mostrar_calendario(
                    mejor_sa.sample,
                    n_enfermeras,
                    n_dias
                )

                
                print("\nMETRICAS SA")

                for nombre, valor in metricas_sa.items():
                    print(nombre, ":", valor)

                # ---------------------------------------------
                # RELLENAR filasSA 
                # ---------------------------------------------
                desequilibrios_SA=[metricas_sa["desequilibrio"]]
                
                filasSA.append({
                                "lambda": lam,
                                "gamma": gamma,
                                "desequilibrio": float(np.mean(desequilibrios_SA)),
                            })
                # ---------------------------------------------
                # EXACT SOLVER
                # SOLO HASTA 18 VARIABLES
                # ---------------------------------------------

                if n_enfermeras * n_dias <= 18:
                    

                    print("")
                    print("+" * 10)

                    exact = dimod.ExactSolver()

                    resultado_exact = exact.sample(bqm)

                    mejor_exact = resultado_exact.first

                    print("\nRESULTADO EXACT SOLVER")
                    print("Energia:", mejor_exact.energy)

                    metricas_exact = evaluar(
                        mejor_exact.sample,
                        n_enfermeras,
                        n_dias
                    )

                    mostrar_calendario(
                        mejor_exact.sample,
                        n_enfermeras,
                        n_dias
                    )

                    

                    print("\nMETRICAS EXACT SOLVER")

                    for nombre, valor in metricas_exact.items():
                        print(nombre, ":", valor)
                    # ---------------------------------------------
                    # RELLENAR filasExact 
                    # ---------------------------------------------
                    desequilibrios_Exact = [metricas_exact["desequilibrio"]]
                                    
                    filasExact.append({
                                "lambda": lam,
                                "gamma": gamma,
                                "desequilibrio": float(np.mean(desequilibrios_Exact)),
                                })
                    # -----------------------------------------
                    # COMPARACION
                    # -----------------------------------------

                    print("")
                    print("\nCOMPARACION DE SOLVERS")
                    print("-" * 40)

                    print("Energia SA:", mejor_sa.energy)
                    print("Energia Exact:", mejor_exact.energy)

                    print("SA factible:", metricas_sa["factible"])
                    print("Exact factible:", metricas_exact["factible"])

                    print(
                        "Diferencia de energia:",
                        mejor_sa.energy - mejor_exact.energy
                    )

                else:

                    print(
                        "\nExactSolver omitido: "
                        "el modelo supera las 18 variables."
                    )

# =====================================================
# 7. CREAR GRAFO HEATMAP
# =====================================================
def heatmap(ax, df, col, titulo, cmap, fmt, cbar_label,isPercentage):
    tabla = df.pivot(index="lambda", columns="gamma", values=col)
    tabla = tabla.loc[LAMBDAS, GAMMAS]
    datos = tabla.values.astype(float)

    if isPercentage is True:
        im = ax.imshow(datos, cmap=cmap, aspect="auto", origin="lower",vmin=0,vmax=100)
        
    else:
        im = ax.imshow(datos, cmap=cmap, aspect="auto", origin="lower")
    ax.set_xticks(range(len(GAMMAS)))
    ax.set_xticklabels(GAMMAS)
    ax.set_yticks(range(len(LAMBDAS)))
    ax.set_yticklabels(LAMBDAS)
    ax.set_xlabel("γ (equidad)")
    ax.set_ylabel("λ (cobertura diaria)")
    ax.set_title(titulo)
        
    vmin, vmax = np.nanmin(datos), np.nanmax(datos)  
    umbral = (vmin + vmax) / 2
    for i in range(datos.shape[0]):
        for j in range(datos.shape[1]):
            v = datos[i, j]
            if np.isnan(v):
                txt, color = "N/A", "black"
            else:
                txt = format(v, fmt)
                color = "white" if v < umbral else "black"
            ax.text(j, i, txt, ha="center", va="center",
                    color=color, fontsize=9)

    plt.colorbar(im, ax=ax, label=cbar_label)

# =====================================================
# 8. CREAR CSV & GENERAR GRAFOS 
# =====================================================
def generarGrafo(fila,tipo):
    df = pd.DataFrame(fila)
    df.to_csv("resultados_barrido_"+tipo+".csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    
    heatmap(ax, df, "desequilibrio",
            "Desequilibrio de carga",
            "Spectral_r", ".2f", "Σ (turnos − F)²",False)
    fig.suptitle(
        f"Barrido de penalizaciones para {tipo} — {n_enfermeras} enfermeras, "
        f"{n_dias} días, 1000 lecturas",
        fontsize=12)
    fig.tight_layout()
    fig.savefig("heatmaps_barrido_"+tipo+".png", dpi=150)
    print("\nGuardados: resultados_barrido_"+tipo+".csv, heatmaps_barrido_"+tipo+".png")

# =====================================================
# 9. EJECUTAR PROGRAMA
# =====================================================
if __name__ == "__main__":
    main()
    generarGrafo(filasSA,"SIMULATED_ANNEALING")
    if len(filasExact)>0:
        generarGrafo(filasExact,"EXACT_SOLVER")
    
