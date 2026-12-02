"""
test_reproductor.py - Tests del reproductor cancelable.

Ejecutar (desde la raiz del repo):
    python -m Neuro_voz.tests.test_reproductor

Usa BackendSimuladoReproduccion: procesos falsos con duracion y codigos de
salida programables. Sin placa de audio.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from Neuro_voz.reproductor import (
    BackendAplay,
    BackendReproduccion,
    BackendSimuladoReproduccion,
    Reproductor,
)

_resultados: list[tuple[str, bool, str]] = []
A, B = Path("/tmp/a.wav"), Path("/tmp/b.wav")
BUSY = (1, "aplay: main:850: audio open error: Device or resource busy")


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


def _rep(**kw) -> tuple[Reproductor, BackendSimuladoReproduccion]:
    be = BackendSimuladoReproduccion(**kw)
    return Reproductor(backend=be, espera_reintento_s=0.05), be


def _esperar_stats(r: Reproductor, campo: str, valor: int, timeout: float = 2.0):
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        if getattr(r.stats, campo) >= valor:
            return
        time.sleep(0.01)
    raise AssertionError(f"stats.{campo}={getattr(r.stats, campo)} (esperado {valor})")


print("\n== Reproductor ==")


@_test("reproducir() no bloquea y la reproduccion termina sola")
def _():
    r, be = _rep(duracion_s=0.5)
    t0 = time.monotonic()
    r.reproducir(A)
    assert time.monotonic() - t0 < 0.05, "reproducir() bloqueo"
    assert r.ocupado()
    assert r.esperar_fin(2.0)
    _esperar_stats(r, "completas", 1)
    assert be.lanzados == [A]


@_test("ULTIMO GANA: una nueva reproduccion corta la anterior")
def _():
    r, be = _rep(duracion_s=0.5)
    r.reproducir(A)
    time.sleep(0.05)
    r.reproducir(B)
    assert be.procesos[0].cortado, "el primer aplay no se corto"
    assert r.esperar_fin(2.0)
    _esperar_stats(r, "completas", 1)
    _esperar_stats(r, "cortadas", 1)
    assert be.lanzados == [A, B]


@_test("detener_actual() corta en el acto y es idempotente")
def _():
    r, be = _rep(duracion_s=1.0)
    r.reproducir(A)
    time.sleep(0.05)
    t0 = time.monotonic()
    r.detener_actual()
    r.detener_actual()
    assert time.monotonic() - t0 < 0.1
    assert not r.ocupado()
    _esperar_stats(r, "cortadas", 1)
    assert r.stats.completas == 0


@_test("'Device or resource busy' -> un reintento y suena")
def _():
    r, be = _rep(duracion_s=0.1, fallos=[BUSY])
    r.reproducir(A)
    _esperar_stats(r, "completas", 1)
    assert be.lanzados == [A, A]
    assert r.stats.reintentos == 1 and r.stats.fallidas == 0


@_test("busy dos veces -> se rinde tras UN reintento (no hay bucle)")
def _():
    r, be = _rep(fallos=[BUSY, BUSY])
    r.reproducir(A)
    _esperar_stats(r, "fallidas", 1)
    time.sleep(0.2)
    assert be.lanzados == [A, A], be.lanzados


@_test("otro error (archivo invalido) -> no se reintenta")
def _():
    r, be = _rep(fallos=[(1, "aplay: test.wav: no es un WAV")])
    r.reproducir(A)
    _esperar_stats(r, "fallidas", 1)
    time.sleep(0.15)
    assert be.lanzados == [A]


@_test("detener_actual() durante la espera del reintento lo cancela")
def _():
    be = BackendSimuladoReproduccion(fallos=[BUSY])
    r = Reproductor(backend=be, espera_reintento_s=0.3)
    r.reproducir(A)
    time.sleep(0.1)             # el vigia esta esperando para reintentar
    r.detener_actual()
    time.sleep(0.4)
    assert be.lanzados == [A], f"reintento no cancelado: {be.lanzados}"


@_test("backend que lanza excepcion -> se cuenta como fallida, no explota")
def _():
    class Roto(BackendReproduccion):
        def lanzar(self, ruta, dispositivo):
            raise RuntimeError("aplay no encontrado")
    r = Reproductor(backend=Roto())
    r.reproducir(A)
    assert r.stats.fallidas == 1 and not r.ocupado()


@_test("cerrar() corta y rechaza reproducciones nuevas")
def _():
    r, be = _rep(duracion_s=1.0)
    r.reproducir(A)
    r.cerrar()
    assert not r.ocupado() and be.procesos[0].cortado
    try:
        r.reproducir(B)
    except RuntimeError:
        return
    raise AssertionError("reproducir() tras cerrar() no lanzo")


@_test("BackendAplay: dispositivo sin CARD= no se puede verificar (None)")
def _():
    assert BackendAplay().dispositivo_presente("default") is None


fallas = [r for r in _resultados if not r[1]]
print(f"\n{len(_resultados) - len(fallas)}/{len(_resultados)} tests OK")
sys.exit(1 if fallas else 0)
