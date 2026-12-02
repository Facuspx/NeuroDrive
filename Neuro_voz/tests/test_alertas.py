"""
test_alertas.py - Tests de la tabla de alertas predefinidas.

Ejecutar (desde la raiz del repo):
    python -m Neuro_voz.tests.test_alertas

Sin hardware ni piper. Incluye un test de SINCRONIA con fsm.py: si alguien
agrega o cambia una frase de REPRODUCIR_VOZ en la FSM y no la carga en
alertas_predefinidas.py, este test falla.
"""

from __future__ import annotations

import re
import sys
import traceback
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from Neuro_voz.alertas_predefinidas import (
    ALERTAS,
    buscar_alerta,
    contiene_texto_corrupto,
    normalizar,
    texto_a_pronunciar,
    textos_a_precalentar,
)

_RAIZ = Path(__file__).resolve().parents[2]
_resultados: list[tuple[str, bool, str]] = []


def _test(nombre: str):
    def wrapper(func):
        try:
            func()
            _resultados.append((nombre, True, ""))
            print(f"  [OK]  {nombre}")
        except AssertionError as e:
            _resultados.append((nombre, False, str(e)))
            print(f"  [FAIL] {nombre}: {e}")
        except Exception as e:
            _resultados.append((nombre, False, f"{type(e).__name__}: {e}"))
            print(f"  [ERROR] {nombre}: {e}")
            traceback.print_exc()
        return func
    return wrapper


print("\n== Alertas predefinidas ==")


@_test("normalizar: quita tildes, mayusculas, signos y espacios extra")
def _():
    assert normalizar("  Atención,  SIGNOS de fatiga detectados. ") == \
        "atencion signos de fatiga detectados"
    assert normalizar("¡Deténgase!") == "detengase"
    assert normalizar("") == ""


@_test("busqueda tolerante: el texto ASCII de la FSM y variantes encuentran la alerta")
def _():
    for variante in (
        "Atencion, signos de fatiga detectados",       # tal cual fsm.py
        "Atención, signos de fatiga detectados",        # con tilde
        "  ATENCION signos de fatiga detectados.  ",    # otra puntuacion
    ):
        a = buscar_alerta(variante)
        assert a is not None and a.clave == "alerta_leve", variante


@_test("texto conocido -> texto hablado con tildes")
def _():
    texto, conocido = texto_a_pronunciar("Atencion, signos de fatiga detectados")
    assert conocido
    assert texto == "Atención. Signos de fatiga detectados."


@_test("texto desconocido -> se devuelve igual, marcado como no conocido")
def _():
    texto, conocido = texto_a_pronunciar("  Mensaje nuevo de prueba ")
    assert not conocido
    assert texto == "Mensaje nuevo de prueba"


@_test("SINCRONIA: toda frase REPRODUCIR_VOZ de fsm.py tiene alerta")
def _():
    fuente = (_RAIZ / "NeuroDrive_Core" / "fsm.py").read_text(encoding="utf-8")
    frases = re.findall(r'mensaje_voz\s*=\s*"([^"]+)"', fuente)
    assert frases, "no se encontro ningun mensaje_voz en fsm.py (cambio el formato?)"
    faltantes = [f for f in frases if buscar_alerta(f) is None]
    assert not faltantes, f"frases de fsm.py sin alerta: {faltantes}"


@_test("textos hablados: sin U+FFFD y sin 'cion' sin tilde (acento mal puesto)")
def _():
    for a in ALERTAS:
        assert not contiene_texto_corrupto(a.texto_hablado), a.clave
        assert not re.search(r"cion\b", a.texto_hablado, re.IGNORECASE), \
            f"{a.clave}: falta tilde en '...cion'"


@_test("tratamiento de usted: ningun texto hablado usa 'detente'")
def _():
    for a in ALERTAS:
        assert "detente" not in normalizar(a.texto_hablado), a.clave


@_test("claves unicas y textos no vacios")
def _():
    claves = [a.clave for a in ALERTAS]
    assert len(claves) == len(set(claves))
    assert all(a.texto_fsm.strip() and a.texto_hablado.strip() for a in ALERTAS)


@_test("textos_a_precalentar: todas las alertas + extras, sin duplicados")
def _():
    t = textos_a_precalentar(extra=["Prueba", "Prueba", "  "])
    assert len(t) == len(ALERTAS) + 1
    assert t[-1] == "Prueba"
    assert len(t) == len(set(t))


@_test("deteccion de texto corrupto (U+FFFD)")
def _():
    assert contiene_texto_corrupto("Atenci�n")
    assert not contiene_texto_corrupto("Atención")


fallas = [r for r in _resultados if not r[1]]
print(f"\n{len(_resultados) - len(fallas)}/{len(_resultados)} tests OK")
sys.exit(1 if fallas else 0)
