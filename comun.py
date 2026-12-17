"""
Conexion con el codigo del grupo (personas 1 y 2).

Todos los scripts de la mejora 3 importan el modelo desde aqui, asi que usan
exactamente el build_bqm y el evaluar del grupo.

Por defecto se usa la V2 (la version acordada por el grupo). Para usar la V3,
cambia la linea del import por:
    from nurse_schedulingV3 import build_bqm, evaluar
El modelo es el mismo en las dos, asi que los resultados de la mejora 3 no cambian.
"""
try:
    from nurse_schedulingV3 import build_bqm, evaluar
except ImportError:
    from nurse_schedulingV2 import build_bqm, evaluar

# Valores comunes del grupo
LAM = 1.3
GAMMA = 0.3


def enfermera_y_dia(k, n_dias):
    """Variable k = n * n_dias + d  ->  (n, d)."""
    return divmod(k, n_dias)


def aristas(bqm):
    """Interacciones del QUBO con peso distinto de 0.

    Las de peso 0 (por ejemplo, la equidad con gamma = 0 en la V2) no hacen falta
    en el chip, asi que no se cuentan para el embedding.
    """
    return [(u, v) for (u, v), peso in bqm.quadratic.items() if peso != 0]
