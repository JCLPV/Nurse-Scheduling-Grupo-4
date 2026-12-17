# -*- coding: utf-8 -*-
"""
nurse_schedulingV3.py  -  Planificacion de turnos de enfermeria con QUBO y CQM (D-Wave Ocean)
=============================================================================================
Parte de Persona 3 (mejora CQM). Archivo AUTOCONTENIDO: no importa ni modifica el codigo
de los companeros. Reproduce con las mismas formulas el modelo QUBO de Persona 1
(build_qubo = build_bqm y evaluar) y construye encima el CQM y todos los experimentos.

Modelo (identico al del grupo)
------------------------------
  Variable q(n,d) = 1 si la enfermera n trabaja el dia d  ->  etiqueta k = n * n_dias + d
  H = a * sum q(n,d)*q(n,d+1)                      (dias consecutivos, duro)
    + lambda * sum_d ( sum_n q(n,d) - W )^2         (cobertura: W enfermeras por dia, duro)
    + gamma  * sum_n ( sum_d q(n,d) - F )^2         (equidad: F = n_dias/n_enfermeras, blando)
  Parametros del grupo: a = 3.5, W = 1, lambda = 1.3, gamma = 0.3.

USO PRINCIPAL (sin subcomandos)
-------------------------------
  python nurse_schedulingV3.py                 # ejecuta TODO, de principio a fin (~45-60 min)
  python nurse_schedulingV3.py --rapido        # misma secuencia en version reducida (~1-3 min)
  python nurse_schedulingV3.py --sin-leap      # todo menos las pruebas con Leap (sin token)
  python nurse_schedulingV3.py --leap-simulado # el paso de Leap se emula en local (prueba de flujo)
La secuencia es: verificar -> exp1 -> exp2 -> exp3 -> escalado -> hibrido. Cada paso guarda sus
resultados al terminar cada serie; si un paso falla, se informa y se continua con el siguiente.

Subcomandos opcionales (para ejecutar una sola parte: python nurse_schedulingV3.py <subcomando> -h)
---------------------------------------------------------------------------------------------
  demo       Resuelve la 3x6 y muestra el calendario (para ver que hace el modelo).
  verificar  Prueba de humo del entorno: versiones, CQM 3x6, solver exacto, conversion,
             equivalencia QUBO <-> CQM y (opcional con --leap) el solver hibrido de Leap.
  exp1       QUBO manual vs CQM convertido, barrido del multiplicador (lambda de Persona 2).
  exp2       Penalizaciones EQUIVALENTES (gamma=1, lambda=a=m): aisla el efecto de las holguras.
  exp3       Efecto del numero de barridos (num_sweeps) del recocido en la brecha QUBO/CQM.
  escalado   Instancias grandes (hasta 2000+ variables) con las ramas locales.
  hibrido    CQM resuelto directamente con LeapHybridCQMSampler (usa --simulado para probar
             el flujo sin gastar token).

Salidas: carpeta 'resultados/' (CSV con una fila por ejecucion, CSV resumen y graficas PNG).
Versiones con las que se desarrollo: dimod 0.12.24, dwave-samplers 1.9.0, dwave-system 1.37.0.
"""

import argparse
import os
import random
import sys
import time

import dimod
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # solo guardamos ficheros; no abre ventanas
import matplotlib.pyplot as plt
from dwave.samplers import SimulatedAnnealingSampler


# =====================================================================================
# 1. PARAMETROS COMUNES DEL GRUPO
# =====================================================================================

A_REF = 3.5                 # penalizacion de dias consecutivos (la del paper, 7/2)
W = 1                       # enfermeras necesarias cada dia
LAMBDA_REF = 1.3            # cobertura (configuracion de referencia)
GAMMA_REF = 0.3             # equidad   (configuracion de referencia)

INSTANCIAS = [(3, 6), (3, 12), (4, 8), (4, 12), (5, 15)]        # (enfermeras, dias)
INSTANCIAS_EXP3 = [(4, 12), (5, 15)]
INSTANCIAS_GRANDES = [(10, 50), (15, 75), (20, 100)]

MULT_GRUPO = [0.5, 1, 1.3, 2, 3, 5]         # los lambda del barrido de Persona 2
MULT_EXP2 = MULT_GRUPO + [10, 20]
MULT_EXP3 = [1, 2, 5]
SWEEPS_EXP3 = [100, 300, 1000, 3000, 10000]
M_QUBO_EQ_ESCALADO = 2.0                    # maximo del QUBO equivalente (exp2)
M_CQM_ESCALADO = 1.0                        # maximo del CQM convertido (exp2)

SEMILLAS = [42, 1, 2, 3, 4]                 # 42 = la del grupo
NUM_READS = 1000
NUM_SWEEPS = 1000                           # valor por defecto de dwave-samplers
TOL = 1e-9

RAMA_MANUAL = "QUBO_manual"                 # QUBO de Persona 1 con gamma=0.3, a=3.5, lambda=m
RAMA_EQUIV = "QUBO_equivalente"             # QUBO con gamma=1, lambda=a=m (mismo paisaje que el CQM)
RAMA_REF = "QUBO_referencia"                # QUBO con (a, lambda, gamma) = (3.5, 1.3, 0.3)
RAMA_CQM = "CQM_convertido"                 # CQM -> BQM con cqm_to_bqm, multiplicador m


# =====================================================================================
# 2. MODELO QUBO DE PERSONA 1  (misma logica que build_bqm y evaluar)
# =====================================================================================

def build_qubo(n_enfermeras, n_dias, lam, gamma, a=A_REF, w=W):
    """QUBO del grupo. Igual que build_bqm de Persona 1, pero con 'a' y 'w' como argumentos
    (en vez de variables globales), para poder usar otros pesos sin tocar nada."""
    bqm = dimod.BinaryQuadraticModel.empty(dimod.BINARY)

    for n in range(n_enfermeras):
        for d in range(n_dias):
            bqm.add_variable(n * n_dias + d, 0.0)

    # 1) dias consecutivos
    for n in range(n_enfermeras):
        for d in range(n_dias - 1):
            bqm.add_interaction(n * n_dias + d, n * n_dias + d + 1, a)

    # 2) cobertura diaria: lam * (sum q - w)^2
    for d in range(n_dias):
        variables = [n * n_dias + d for n in range(n_enfermeras)]
        bqm.offset += lam * w ** 2
        for k in variables:
            bqm.add_variable(k, lam * (1 - 2 * w))
        for i in range(len(variables)):
            for j in range(i + 1, len(variables)):
                bqm.add_interaction(variables[i], variables[j], 2 * lam)

    # 3) equidad: gamma * (sum q - F)^2
    f = n_dias / n_enfermeras
    for n in range(n_enfermeras):
        variables = [n * n_dias + d for d in range(n_dias)]
        bqm.offset += gamma * f ** 2
        for k in variables:
            bqm.add_variable(k, gamma * (1 - 2 * f))
        for i in range(len(variables)):
            for j in range(i + 1, len(variables)):
                bqm.add_interaction(variables[i], variables[j], 2 * gamma)

    return bqm


def evaluar(solucion, n_enfermeras, n_dias, w=W):
    """Comprueba una solucion (dict k -> 0/1). Mismas claves que evaluar de Persona 1, mas
    'desequilibrio_maxmin' = max - min de dias trabajados (la metrica acordada por el grupo)."""
    turnos = [int(sum(solucion[n * n_dias + d] for d in range(n_dias)))
              for n in range(n_enfermeras)]
    cobertura = [int(sum(solucion[n * n_dias + d] for n in range(n_enfermeras)))
                 for d in range(n_dias)]
    consecutivos = sum(solucion[n * n_dias + d] * solucion[n * n_dias + d + 1]
                       for n in range(n_enfermeras) for d in range(n_dias - 1))
    f = n_dias / n_enfermeras
    cobertura_ok = all(t == w for t in cobertura)
    consecutivos_ok = consecutivos == 0
    return {
        "turnos_enfermeras": turnos,
        "cobertura_dias": cobertura,
        "consecutivos": consecutivos,
        "desequilibrio": sum((t - f) ** 2 for t in turnos),      # suma de cuadrados (Persona 1)
        "desequilibrio_maxmin": max(turnos) - min(turnos),        # metrica acordada
        "cobertura_ok": cobertura_ok,
        "consecutivos_ok": consecutivos_ok,
        "factible": cobertura_ok and consecutivos_ok,
    }


def mostrar_calendario(solucion, n_enfermeras, n_dias):
    print("\nCALENDARIO DE TURNOS")
    print("-" * 50)
    print("Enfermera", end="\t")
    for d in range(n_dias):
        print(f"D{d + 1}", end="\t")
    print()
    for n in range(n_enfermeras):
        print(f"E{n + 1}", end="\t\t")
        for d in range(n_dias):
            print(solucion[n * n_dias + d], end="\t")
        print()


# =====================================================================================
# 3. MODELO CQM (parte de Persona 3)
# =====================================================================================

def build_cqm(n_enfermeras, n_dias, w=W):
    """
    CQM: objetivo + restricciones explicitas, con las MISMAS etiquetas k que el QUBO.
      Objetivo:     sum_n ( sum_d q(n,d) - F )^2                  (equidad, sin peso)
      Cobertura:    sum_n q(n,d) == w   para cada dia               (igualdad)
      Consecutivos: q(n,d) + q(n,d+1) <= 1                          (desigualdad lineal)
    """
    cqm = dimod.ConstrainedQuadraticModel()
    q = {(n, d): dimod.Binary(n * n_dias + d)
         for n in range(n_enfermeras) for d in range(n_dias)}
    f = n_dias / n_enfermeras
    cqm.set_objective(sum((sum(q[n, d] for d in range(n_dias)) - f) ** 2
                          for n in range(n_enfermeras)))
    for d in range(n_dias):
        cqm.add_constraint(sum(q[n, d] for n in range(n_enfermeras)) == w,
                           label=f"cobertura_{d}")
    for n in range(n_enfermeras):
        for d in range(n_dias - 1):
            cqm.add_constraint(q[n, d] + q[n, d + 1] <= 1, label=f"consec_{n}_{d}")
    return cqm


# =====================================================================================
# 4. RAMAS, METRICAS Y MOTOR DE BARRIDOS
# =====================================================================================

def preparar_modelo(rama, n_enf, n_dias, m, cache):
    """Devuelve (bqm, invert). 'invert' recupera las variables originales (solo en el CQM)."""
    clave = (rama, n_enf, n_dias, m)
    if clave in cache:
        return cache[clave]
    if rama == RAMA_MANUAL:
        res = (build_qubo(n_enf, n_dias, m, GAMMA_REF, a=A_REF), None)
    elif rama == RAMA_EQUIV:
        res = (build_qubo(n_enf, n_dias, m, 1.0, a=m), None)
    elif rama == RAMA_REF:
        res = (build_qubo(n_enf, n_dias, LAMBDA_REF, GAMMA_REF, a=A_REF), None)
    elif rama == RAMA_CQM:
        ck = ("cqm", n_enf, n_dias)
        if ck not in cache:
            cache[ck] = build_cqm(n_enf, n_dias)
        res = dimod.cqm_to_bqm(cache[ck], lagrange_multiplier=m)
    else:
        raise ValueError(f"rama desconocida: {rama}")
    cache[clave] = res
    return res


def metricas_lecturas(muestras, n_enf, n_dias):
    """Metricas sobre TODAS las lecturas (muestras con solo las variables originales).
    valida = cumple cobertura y no consecutivos; optima = valida con desequilibrio max-min = 0."""
    total = validas = optimas = 0
    difs = []
    for s in muestras:
        total += 1
        m = evaluar(s, n_enf, n_dias)
        if m["factible"]:
            validas += 1
            difs.append(m["desequilibrio_maxmin"])
            if m["desequilibrio_maxmin"] == 0:
                optimas += 1
    return {
        "pct_validas": 100.0 * validas / total,
        "pct_optimas": 100.0 * optimas / total,
        "exito": optimas > 0,                                   # al menos una lectura optima
        "desequilibrio_medio": float(np.mean(difs)) if difs else np.nan,
        "desequilibrio_mejor": float(min(difs)) if difs else np.nan,
    }


def barrido(instancias, configs, sweeps_lista, semillas, lecturas, salida, prefijo):
    """
    Motor comun de exp1, exp2, exp3 y escalado.
    configs: lista de (rama, m)  (m = None para la rama de referencia).
    Devuelve el DataFrame con una fila por (instancia, rama, m, sweeps, semilla).
    """
    os.makedirs(salida, exist_ok=True)
    sampler = SimulatedAnnealingSampler()
    filas = []
    for (n_enf, n_dias) in instancias:
        cache = {}
        print(f"\n=== Instancia {n_enf}x{n_dias} ({n_enf * n_dias} variables originales) ===",
              flush=True)
        for (rama, m) in configs:
            bqm, invert = preparar_modelo(rama, n_enf, n_dias, m, cache)
            for sweeps in sweeps_lista:
                for semilla in semillas:
                    t0 = time.time()
                    res = sampler.sample(bqm, num_reads=lecturas, seed=semilla,
                                         num_sweeps=sweeps)
                    dt = time.time() - t0
                    if invert is None:
                        muestras = (dict(f.sample) for f in res.data(["sample"]))
                    else:
                        muestras = (invert(f.sample) for f in res.data(["sample"]))
                    r = metricas_lecturas(muestras, n_enf, n_dias)
                    filas.append({"rama": rama, "n_enf": n_enf, "n_dias": n_dias,
                                  "multiplicador": np.nan if m is None else m,
                                  "num_sweeps": sweeps, "semilla": semilla,
                                  "lecturas": lecturas, "n_variables": len(bqm.variables),
                                  "tiempo_s": dt, **r})
            pd.DataFrame(filas).to_csv(os.path.join(salida, f"{prefijo}_resultados.csv"),
                                       index=False)
            ult = [f for f in filas if f["rama"] == rama][-len(semillas):]
            print(f"  {rama:17s} m={'-' if m is None else m:<5} sweeps={sweeps_lista[-1]:<6} "
                  f"validas={np.mean([u['pct_validas'] for u in ult]):5.1f}% "
                  f"optimas={np.mean([u['pct_optimas'] for u in ult]):5.1f}% "
                  f"t={np.mean([u['tiempo_s'] for u in ult]):.1f}s", flush=True)
    return pd.DataFrame(filas)


def resumir(df, salida, prefijo):
    clave = ["rama", "n_enf", "n_dias", "multiplicador", "num_sweeps"]
    resumen = (df.groupby(clave, dropna=False)
                 .agg(n_variables=("n_variables", "first"),
                      pct_validas_media=("pct_validas", "mean"),
                      pct_validas_std=("pct_validas", "std"),
                      pct_optimas_media=("pct_optimas", "mean"),
                      pct_optimas_std=("pct_optimas", "std"),
                      tasa_exito_pct=("exito", lambda x: 100 * np.mean(x)),
                      desequilibrio_medio=("desequilibrio_medio", "mean"),
                      desequilibrio_mejor_medio=("desequilibrio_mejor", "mean"),
                      tiempo_medio_s=("tiempo_s", "mean"))
                 .reset_index())
    resumen.to_csv(os.path.join(salida, f"{prefijo}_resumen.csv"), index=False)
    return resumen


# =====================================================================================
# 5. GRAFICAS
# =====================================================================================

ESTILOS = {RAMA_MANUAL: "o-", RAMA_EQUIV: "o-", RAMA_REF: "^-", RAMA_CQM: "s--"}


def grafica_multiplicador(resumen, instancias, salida, prefijo, xlabel):
    """Fila 1: % lecturas validas; fila 2: % lecturas optimas; una columna por instancia."""
    ramas = [r for r in (RAMA_MANUAL, RAMA_EQUIV, RAMA_CQM) if r in set(resumen.rama)]
    fig, axes = plt.subplots(2, len(instancias), figsize=(4 * len(instancias), 6.5),
                             sharey=True, squeeze=False)
    for j, (n_enf, n_dias) in enumerate(instancias):
        for i, (col, etiqueta) in enumerate((("pct_validas", "% lecturas válidas"),
                                             ("pct_optimas", "% lecturas óptimas"))):
            ax = axes[i][j]
            for rama in ramas:
                r = resumen[(resumen.rama == rama) & (resumen.n_enf == n_enf)
                            & (resumen.n_dias == n_dias)].sort_values("multiplicador")
                ax.errorbar(r.multiplicador, r[col + "_media"], yerr=r[col + "_std"].fillna(0),
                            fmt=ESTILOS[rama], capsize=3, label=rama)
            if i == 0:
                nv = int(resumen[(resumen.rama == RAMA_CQM) & (resumen.n_enf == n_enf)
                                 & (resumen.n_dias == n_dias)].n_variables.iloc[0])
                ax.set_title(f"{n_enf}x{n_dias} (CQM: {nv} var.)")
            ax.set_xscale("log")
            ax.set_ylim(-3, 103)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(etiqueta)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, f"{prefijo}_curvas.png"), dpi=150)
    plt.close(fig)


def grafica_sweeps(resumen, salida, prefijo):
    """% optimas frente a num_sweeps y frente al tiempo (a igual coste de computo)."""
    instancias = sorted(set(zip(resumen.n_enf, resumen.n_dias)))
    mults = sorted(resumen.multiplicador.dropna().unique())
    for eje, nombre, sufijo in (("num_sweeps", "num_sweeps (barridos)", "sweeps"),
                                ("tiempo_medio_s", "tiempo medio por ejecución (s)", "tiempo")):
        fig, axes = plt.subplots(len(instancias), len(mults),
                                 figsize=(4.2 * len(mults), 3.4 * len(instancias)),
                                 sharey=True, squeeze=False)
        for i, (n_enf, n_dias) in enumerate(instancias):
            for j, m in enumerate(mults):
                ax = axes[i][j]
                for rama in (RAMA_EQUIV, RAMA_CQM):
                    r = resumen[(resumen.rama == rama) & (resumen.n_enf == n_enf)
                                & (resumen.n_dias == n_dias)
                                & (resumen.multiplicador == m)].sort_values("num_sweeps")
                    ax.errorbar(r[eje], r.pct_optimas_media, yerr=r.pct_optimas_std.fillna(0),
                                fmt=ESTILOS[rama], capsize=3, label=rama)
                ax.set_xscale("log")
                ax.set_ylim(-3, 103)
                ax.grid(alpha=0.3)
                ax.set_title(f"{n_enf}x{n_dias}, m = {m:g}")
                if i == len(instancias) - 1:
                    ax.set_xlabel(nombre)
                if j == 0:
                    ax.set_ylabel("% lecturas óptimas")
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(salida, f"{prefijo}_{sufijo}.png"), dpi=150)
        plt.close(fig)


def grafica_escalado(resumen, salida, prefijo):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for rama in (RAMA_REF, RAMA_EQUIV, RAMA_CQM):
        r = resumen[resumen.rama == rama].copy()
        if r.empty:
            continue
        r["vars_orig"] = r.n_enf * r.n_dias
        r = r.sort_values("vars_orig")
        ax1.errorbar(r.vars_orig, r.pct_optimas_media, yerr=r.pct_optimas_std.fillna(0),
                     fmt=ESTILOS[rama], capsize=3, label=rama)
        ax2.plot(r.vars_orig, r.tiempo_medio_s, ESTILOS[rama], label=rama)
    ax1.set_xlabel("variables originales (enfermeras x días)")
    ax1.set_ylabel("% lecturas óptimas")
    ax1.set_ylim(-3, 103)
    ax2.set_xlabel("variables originales (enfermeras x días)")
    ax2.set_ylabel("tiempo medio por ejecución (s)")
    ax2.set_yscale("log")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(salida, f"{prefijo}_curvas.png"), dpi=150)
    plt.close(fig)


# =====================================================================================
# 6. SUBCOMANDOS
# =====================================================================================

def parse_instancias(texto, defecto):
    if not texto:
        return defecto
    return [tuple(int(v) for v in t.lower().split("x")) for t in texto.split(",")]


def parse_lista(texto, tipo, defecto):
    return [tipo(v) for v in texto.split(",")] if texto else defecto


def cmd_demo(args):
    n_enf, n_dias = 3, 6
    print("DEMO 3x6: QUBO con penalizaciones equivalentes (m = 2), recocido simulado, seed 42")
    bqm = build_qubo(n_enf, n_dias, 2.0, 1.0, a=2.0)
    mejor = SimulatedAnnealingSampler().sample(bqm, num_reads=NUM_READS, seed=42,
                                               num_sweeps=NUM_SWEEPS).first
    mostrar_calendario(mejor.sample, n_enf, n_dias)
    m = evaluar(mejor.sample, n_enf, n_dias)
    print("\nMETRICAS")
    for k, v in m.items():
        print(f"  {k}: {v}")
    print("\nCQM de la misma instancia:")
    cqm = build_cqm(n_enf, n_dias)
    print(f"  variables: {len(cqm.variables)}, restricciones: {len(cqm.constraints)}")
    bqm2, _ = dimod.cqm_to_bqm(cqm, lagrange_multiplier=2.0)
    print(f"  tras cqm_to_bqm: {len(bqm2.variables)} variables (las holguras duplican el tamano)")


def verificar_equivalencia(n_enf=3, n_dias=6, n_pruebas=6):
    """Minimizando las holguras, la energia del CQM convertido (multiplicador m) coincide con
    la del QUBO equivalente (gamma=1, lambda=a=m). Se comprueba con ExactSolver sobre las holguras."""
    cqm = build_cqm(n_enf, n_dias)
    originales = list(range(n_enf * n_dias))
    rnd = random.Random(0)
    peor = 0.0
    for m in (0.5, 1.3, 5.0):
        bqm, _ = dimod.cqm_to_bqm(cqm, lagrange_multiplier=m)
        qubo = build_qubo(n_enf, n_dias, m, 1.0, a=m)
        for _ in range(n_pruebas):
            x = {k: rnd.randint(0, 1) for k in originales}
            sub = bqm.copy()
            sub.fix_variables(x)
            e_cqm = dimod.ExactSolver().sample(sub).first.energy
            peor = max(peor, abs(e_cqm - qubo.energy(x)))
    return peor


def cmd_verificar(args):
    import importlib.metadata as md
    print("=== 1. VERSIONES ===")
    for pkg in ("dimod", "dwave-samplers", "dwave-system"):
        try:
            print(f"{pkg}: {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"{pkg}: NO INSTALADO")

    print("\n=== 2. CQM 3x6 ===")
    cqm = build_cqm(3, 6)
    n_cob = sum(1 for lb in cqm.constraints if str(lb).startswith("cobertura"))
    n_con = sum(1 for lb in cqm.constraints if str(lb).startswith("consec"))
    print("Variables:", len(cqm.variables), "(esperado 18)")
    print("Restricciones de cobertura:", n_cob, "(esperado 6)")
    print("Restricciones de consecutivos:", n_con, "(esperado 15)")

    print("\n=== 3. EXACT CQM SOLVER ===")
    t0 = time.time()
    exacto = dimod.ExactCQMSolver().sample_cqm(cqm)
    factibles = exacto.filter(lambda s: s.is_feasible)
    e_min = factibles.first.energy
    optimos = factibles.filter(lambda s: abs(s.energy - e_min) < TOL)
    print(f"Tiempo: {time.time() - t0:.1f} s")
    print("Muestras factibles:", len(factibles), "(esperado 96)")
    print("Energia minima (objetivo):", e_min, "(esperado 0)")
    print("Soluciones optimas:", len(optimos), "(esperado 30)")

    print("\n=== 4. CQM -> BQM + RECOCIDO SIMULADO ===")
    for m in (1.3, 5.0):
        bqm, invert = dimod.cqm_to_bqm(cqm, lagrange_multiplier=m)
        res = SimulatedAnnealingSampler().sample(bqm, num_reads=NUM_READS, seed=42)
        validas = sum(1 for f in res.data(["sample"]) if cqm.check_feasible(invert(f.sample)))
        print(f"Multiplicador {m}: variables BQM = {len(bqm.variables)} (esperado 33); "
              f"lecturas validas = {validas / 10:.1f} %  (esperado 92.5 % con 1.3 y 96.0 % con 5.0)")

    print("\n=== 5. EQUIVALENCIA QUBO <-> CQM ===")
    peor = verificar_equivalencia()
    print(f"Diferencia maxima de energia = {peor:.1e}  ({'OK' if peor < 1e-9 else 'REVISAR'})")

    print("\n=== 6. LEAP HIBRIDO CQM ===")
    if not args.leap:
        print("Omitido (usa --leap para probar el token).")
        return
    try:
        from dwave.system import LeapHybridCQMSampler
        sampler = LeapHybridCQMSampler()
        t_min = sampler.min_time_limit(cqm)
        print("Tiempo minimo del solver para este CQM (s):", t_min)
        t0 = time.time()
        res = sampler.sample_cqm(cqm, time_limit=t_min, label="nurse-3x6-verificar")
        res.resolve()
        print(f"Tiempo de pared: {time.time() - t0:.1f} s")
        feas = res.filter(lambda s: s.is_feasible)
        print("Soluciones factibles devueltas:", len(feas))
        if len(feas):
            print("Mejor objetivo factible:", feas.first.energy, "(esperado 0)")
    except Exception as e:
        print("No se pudo usar Leap:", type(e).__name__, "-", e)


def cmd_exp1(args):
    inst = parse_instancias(args.instancias, INSTANCIAS)
    mults = parse_lista(args.multiplicadores, float, MULT_GRUPO)
    configs = [(RAMA_MANUAL, m) for m in mults] + [(RAMA_CQM, m) for m in mults]
    df = barrido(inst, configs, [NUM_SWEEPS], SEMILLAS[:args.semillas], args.lecturas,
                 args.salida, "exp1")
    res = resumir(df, args.salida, "exp1")
    grafica_multiplicador(res, inst, args.salida, "exp1", "multiplicador / λ")
    print(f"\nGuardado en '{args.salida}/': exp1_resultados.csv, exp1_resumen.csv, exp1_curvas.png")


def cmd_exp2(args):
    inst = parse_instancias(args.instancias, INSTANCIAS)
    mults = parse_lista(args.multiplicadores, float, MULT_EXP2)
    configs = [(RAMA_EQUIV, m) for m in mults] + [(RAMA_CQM, m) for m in mults]
    print(f"Comprobacion de equivalencia QUBO<->CQM: diferencia maxima = "
          f"{verificar_equivalencia():.1e}")
    df = barrido(inst, configs, [NUM_SWEEPS], SEMILLAS[:args.semillas], args.lecturas,
                 args.salida, "exp2")
    res = resumir(df, args.salida, "exp2")
    grafica_multiplicador(res, inst, args.salida, "exp2",
                          "multiplicador m  (γ=1, λ=a=m en el QUBO)")
    print(f"\nGuardado en '{args.salida}/': exp2_resultados.csv, exp2_resumen.csv, exp2_curvas.png")


def cmd_exp3(args):
    inst = parse_instancias(args.instancias, INSTANCIAS_EXP3)
    mults = parse_lista(args.multiplicadores, float, MULT_EXP3)
    sweeps = parse_lista(args.sweeps, int, SWEEPS_EXP3)
    configs = [(RAMA_EQUIV, m) for m in mults] + [(RAMA_CQM, m) for m in mults]
    df = barrido(inst, configs, sweeps, SEMILLAS[:args.semillas], args.lecturas,
                 args.salida, "exp3")
    res = resumir(df, args.salida, "exp3")
    grafica_sweeps(res, args.salida, "exp3")
    print(f"\nGuardado en '{args.salida}/': exp3_resultados.csv, exp3_resumen.csv, "
          f"exp3_sweeps.png, exp3_tiempo.png")


def cmd_escalado(args):
    inst = parse_instancias(args.instancias, INSTANCIAS_GRANDES)
    todas = {RAMA_REF: (RAMA_REF, None),
             RAMA_EQUIV: (RAMA_EQUIV, M_QUBO_EQ_ESCALADO),
             RAMA_CQM: (RAMA_CQM, M_CQM_ESCALADO)}
    nombres = parse_lista(args.ramas, str, [RAMA_REF, RAMA_EQUIV, RAMA_CQM])
    configs = [todas[r] for r in nombres]
    df = barrido(inst, configs, [NUM_SWEEPS], SEMILLAS[:args.semillas], args.lecturas,
                 args.salida, "escalado")
    res = resumir(df, args.salida, "escalado")
    grafica_escalado(res, args.salida, "escalado")
    print("\n" + res[["rama", "n_enf", "n_dias", "n_variables", "pct_validas_media",
                      "pct_optimas_media", "tasa_exito_pct", "tiempo_medio_s"]]
          .round(2).to_string(index=False))
    print(f"\nGuardado en '{args.salida}/': escalado_resultados.csv, escalado_resumen.csv, "
          f"escalado_curvas.png")


# ---------------------------- hibrido de Leap ----------------------------------------

class SamplerSimulado:
    """Imita LeapHybridCQMSampler SOLO para probar el flujo sin token (usa recocido local).
    Sus resultados NO sirven para el trabajo."""

    def min_time_limit(self, cqm):
        return 5

    def sample_cqm(self, cqm, time_limit=None, label=None):
        bqm, invert = dimod.cqm_to_bqm(cqm, lagrange_multiplier=2.0)
        res = SimulatedAnnealingSampler().sample(bqm, num_reads=200, num_sweeps=1000)
        muestras = [invert(f.sample) for f in res.data(["sample"])]
        ss = dimod.SampleSet.from_samples_cqm(muestras, cqm)
        ss.info.update({"charge_time": 0, "run_time": 0, "qpu_access_time": 0})
        return ss


def ejecutar_hibrido(sampler, cqm, n_enf, n_dias, time_limit, etiqueta):
    t0 = time.time()
    res = sampler.sample_cqm(cqm, time_limit=time_limit, label=etiqueta)
    res.resolve()                                  # esperar a que llegue el resultado
    dt = time.time() - t0
    factibles = res.filter(lambda s: s.is_feasible)
    fila = {
        "n_factibles_devueltas": len(factibles),   # ojo: pueden estar repetidas
        "tiempo_pared_s": dt,
        "tiempo_cobrado_s": res.info.get("charge_time", np.nan) / 1e6,
        "tiempo_ejecucion_s": res.info.get("run_time", np.nan) / 1e6,
        "tiempo_qpu_s": res.info.get("qpu_access_time", np.nan) / 1e6,
        "factible": False, "exito": False,
        "objetivo_mejor": np.nan, "desequilibrio_mejor": np.nan, "n_optimas_devueltas": 0,
    }
    if len(factibles):
        mejor = factibles.first
        m = evaluar(dict(mejor.sample), n_enf, n_dias)
        fila.update(
            factible=bool(m["factible"]),
            objetivo_mejor=float(mejor.energy),
            desequilibrio_mejor=int(m["desequilibrio_maxmin"]),
            exito=bool(m["factible"] and m["desequilibrio_maxmin"] == 0),
            n_optimas_devueltas=int(sum(1 for f in factibles.data(["energy"])
                                        if abs(f.energy) < TOL)),
        )
    return fila


def cmd_hibrido(args):
    inst = parse_instancias(args.instancias, INSTANCIAS + INSTANCIAS_GRANDES)
    os.makedirs(args.salida, exist_ok=True)
    if args.simulado:
        print(">>> MODO SIMULADO: no se usa Leap (solo prueba del flujo)\n")
        sampler = SamplerSimulado()
    else:
        from dwave.system import LeapHybridCQMSampler
        sampler = LeapHybridCQMSampler()           # lee el token de tu configuracion

    filas = []
    for (n_enf, n_dias) in inst:
        cqm = build_cqm(n_enf, n_dias)
        t_min = sampler.min_time_limit(cqm)
        time_limit = max(t_min, t_min * args.factor_tiempo)
        print(f"=== Instancia {n_enf}x{n_dias} | tiempo minimo: {t_min} s | "
              f"time_limit usado: {time_limit} s ===", flush=True)
        reps = args.repeticiones if n_enf * n_dias <= 100 else args.repeticiones_grandes
        for rep in range(reps):
            try:
                fila = ejecutar_hibrido(sampler, cqm, n_enf, n_dias, time_limit,
                                        f"nurse-{n_enf}x{n_dias}-rep{rep}")
            except Exception as e:                 # red, token, cuota...
                print(f"  repeticion {rep}: ERROR {type(e).__name__}: {e}")
                continue
            fila.update(n_enf=n_enf, n_dias=n_dias, repeticion=rep,
                        time_limit_s=time_limit, simulado=args.simulado)
            filas.append(fila)
            pd.DataFrame(filas).to_csv(os.path.join(args.salida, "hibrido_resultados.csv"),
                                       index=False)
            print(f"  rep {rep}: exito={fila['exito']} objetivo={fila['objetivo_mejor']} "
                  f"pared={fila['tiempo_pared_s']:.1f}s", flush=True)
    if not filas:
        print("No se obtuvo ningun resultado.")
        return
    df = pd.DataFrame(filas)
    resumen = (df.groupby(["n_enf", "n_dias"])
                 .agg(repeticiones=("exito", "size"),
                      tasa_exito_pct=("exito", lambda x: 100 * np.mean(x)),
                      tasa_factible_pct=("factible", lambda x: 100 * np.mean(x)),
                      objetivo_mejor_medio=("objetivo_mejor", "mean"),
                      factibles_devueltas_media=("n_factibles_devueltas", "mean"),
                      optimas_devueltas_media=("n_optimas_devueltas", "mean"),
                      tiempo_pared_medio_s=("tiempo_pared_s", "mean"),
                      tiempo_cobrado_medio_s=("tiempo_cobrado_s", "mean"),
                      time_limit_s=("time_limit_s", "first"))
                 .reset_index())
    resumen.to_csv(os.path.join(args.salida, "hibrido_resumen.csv"), index=False)
    print("\n" + resumen.round(2).to_string(index=False))
    print(f"\nGuardado en '{args.salida}/': hibrido_resultados.csv, hibrido_resumen.csv")


# =====================================================================================
# 7. EJECUCION COMPLETA (sin subcomandos)
# =====================================================================================

def cmd_todo(args):
    """Ejecuta verificar, exp1, exp2, exp3, escalado e hibrido en secuencia."""
    ns, sal = argparse.Namespace, args.salida
    usar_leap = not (args.sin_leap or args.leap_simulado)
    if args.rapido:
        pasos = [
            ("1/6  Verificacion del entorno", cmd_verificar, ns(leap=usar_leap)),
            ("2/6  Experimento 1 (QUBO manual vs CQM)", cmd_exp1,
             ns(instancias="3x6,4x8", multiplicadores="1,2", semillas=2, lecturas=NUM_READS, salida=sal)),
            ("3/6  Experimento 2 (penalizaciones equivalentes)", cmd_exp2,
             ns(instancias="3x6,4x8", multiplicadores="1,2,5", semillas=2, lecturas=NUM_READS, salida=sal)),
            ("4/6  Experimento 3 (numero de barridos)", cmd_exp3,
             ns(instancias="4x12", multiplicadores="2", sweeps="100,1000", semillas=2,
                lecturas=NUM_READS, salida=sal)),
            ("5/6  Escalado a instancias grandes", cmd_escalado,
             ns(instancias="10x50", ramas="", semillas=1, lecturas=200, salida=sal)),
            ("6/6  Solver hibrido de Leap", cmd_hibrido,
             ns(instancias="3x6", repeticiones=2, repeticiones_grandes=2, factor_tiempo=1.0,
                simulado=args.leap_simulado, salida=sal)),
        ]
        print("MODO RAPIDO: version reducida de cada experimento (no usar para los resultados finales).")
    else:
        pasos = [
            ("1/6  Verificacion del entorno", cmd_verificar, ns(leap=usar_leap)),
            ("2/6  Experimento 1 (QUBO manual vs CQM)", cmd_exp1,
             ns(instancias="", multiplicadores="", semillas=5, lecturas=NUM_READS, salida=sal)),
            ("3/6  Experimento 2 (penalizaciones equivalentes)", cmd_exp2,
             ns(instancias="", multiplicadores="", semillas=5, lecturas=NUM_READS, salida=sal)),
            ("4/6  Experimento 3 (numero de barridos)", cmd_exp3,
             ns(instancias="", multiplicadores="", sweeps="", semillas=3, lecturas=NUM_READS, salida=sal)),
            ("5/6  Escalado a instancias grandes", cmd_escalado,
             ns(instancias="", ramas="", semillas=3, lecturas=200, salida=sal)),
            ("6/6  Solver hibrido de Leap", cmd_hibrido,
             ns(instancias="", repeticiones=10, repeticiones_grandes=3, factor_tiempo=1.0,
                simulado=args.leap_simulado, salida=sal)),
        ]
        print("EJECUCION COMPLETA: unos 45-60 minutos en total. "
              "Para una prueba corta usa --rapido.")
    if args.sin_leap:
        pasos = pasos[:-1]
        print("(--sin-leap: se omite el paso del solver hibrido de Leap)")

    informe, t_total = [], time.time()
    for nombre, fn, a in pasos:
        print("\n" + "#" * 84 + f"\n# {nombre}\n" + "#" * 84, flush=True)
        t0 = time.time()
        try:
            fn(a)
            estado = "OK"
        except Exception as e:                       # un fallo no detiene el resto
            estado = f"ERROR: {type(e).__name__}: {e}"
            print(f"\n!!! {nombre} fallo -> {estado}", flush=True)
        informe.append((nombre, estado, time.time() - t0))

    print("\n" + "=" * 84 + "\nRESUMEN DE LA EJECUCION\n" + "=" * 84)
    for nombre, estado, dt in informe:
        print(f"  {nombre:52s} {dt / 60:6.1f} min   {estado}")
    print(f"\nTiempo total: {(time.time() - t_total) / 60:.1f} min")
    print(f"Resultados (CSV y graficas) en la carpeta '{sal}/'")


# =====================================================================================
# 7. LINEA DE COMANDOS
# =====================================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Turnos de enfermeria con QUBO y CQM (D-Wave Ocean). Ver cabecera del archivo.",
        epilog="Sin subcomando se ejecuta TODO. Ejemplos:  python nurse_schedulingV3.py  |  "
               "python nurse_schedulingV3.py --rapido  |  python nurse_schedulingV3.py --sin-leap  |  "
               "python nurse_schedulingV3.py exp2 --instancias 3x6,4x12 --semillas 3")
    ap.add_argument("--rapido", action="store_true",
                    help="(sin subcomando) version reducida de toda la secuencia, para probar")
    ap.add_argument("--sin-leap", action="store_true",
                    help="(sin subcomando) omite los pasos que usan Leap (no hace falta token)")
    ap.add_argument("--leap-simulado", action="store_true",
                    help="(sin subcomando) emula el paso de Leap en local, solo para probar el flujo")
    ap.add_argument("--salida", default="resultados",
                    help="(sin subcomando) carpeta de salida (por defecto 'resultados')")
    sub = ap.add_subparsers(dest="comando", required=False)

    def comun(p, semillas=5, lecturas=NUM_READS):
        p.add_argument("--instancias", default="", help="ej: 3x6,4x12")
        p.add_argument("--semillas", type=int, default=semillas,
                       help=f"numero de semillas (por defecto {semillas})")
        p.add_argument("--lecturas", type=int, default=lecturas,
                       help=f"lecturas del recocido (por defecto {lecturas})")
        p.add_argument("--salida", default="resultados", help="carpeta de salida")

    sub.add_parser("demo", help="resuelve la 3x6 y muestra el calendario").set_defaults(f=cmd_demo)

    p = sub.add_parser("verificar", help="prueba de humo del entorno")
    p.add_argument("--leap", action="store_true", help="probar tambien el token de Leap")
    p.set_defaults(f=cmd_verificar)

    p = sub.add_parser("exp1", help="QUBO manual vs CQM, barrido del multiplicador")
    comun(p)
    p.add_argument("--multiplicadores", default="", help="ej: 0.5,1,2")
    p.set_defaults(f=cmd_exp1)

    p = sub.add_parser("exp2", help="penalizaciones equivalentes (gamma=1, lambda=a=m)")
    comun(p)
    p.add_argument("--multiplicadores", default="", help="ej: 0.5,1,2,10")
    p.set_defaults(f=cmd_exp2)

    p = sub.add_parser("exp3", help="efecto del numero de barridos")
    comun(p, semillas=3)
    p.add_argument("--multiplicadores", default="", help="ej: 1,2,5")
    p.add_argument("--sweeps", default="", help="ej: 100,1000,10000")
    p.set_defaults(f=cmd_exp3)

    p = sub.add_parser("escalado", help="instancias grandes con las ramas locales")
    comun(p, semillas=3, lecturas=200)
    p.add_argument("--ramas", default="",
                   help=f"{RAMA_REF},{RAMA_EQUIV},{RAMA_CQM} (por defecto las tres)")
    p.set_defaults(f=cmd_escalado)

    p = sub.add_parser("hibrido", help="CQM con LeapHybridCQMSampler")
    p.add_argument("--instancias", default="",
                   help="ej: 3x6,10x50 (por defecto las del grupo y las grandes)")
    p.add_argument("--repeticiones", type=int, default=10,
                   help="repeticiones en las instancias del grupo (por defecto 10)")
    p.add_argument("--repeticiones-grandes", type=int, default=3,
                   help="repeticiones en instancias de mas de 100 variables (por defecto 3)")
    p.add_argument("--factor-tiempo", type=float, default=1.0,
                   help="time_limit = factor x tiempo minimo del solver")
    p.add_argument("--simulado", action="store_true", help="probar el flujo sin Leap")
    p.add_argument("--salida", default="resultados", help="carpeta de salida")
    p.set_defaults(f=cmd_hibrido)

    args = ap.parse_args()
    if args.comando is None:        # sin subcomando: ejecutar TODO
        cmd_todo(args)
    else:
        args.f(args)


if __name__ == "__main__":
    main()
