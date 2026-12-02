"""
Neuro_voz/test_voz.py - Prueba standalone del modulo de voz EN LA PI.

Recorre, con el hardware real (Piper + WM8960), los mismos casos que el
Despachador le va a pedir al actuador en el sistema completo. No necesita
el Core corriendo ni las colas POSIX.

Ejecutar desde la raiz del repo, con el .venv activo:

    python -m Neuro_voz.test_voz                 # todas las etapas
    python -m Neuro_voz.test_voz --solo 1 2      # algunas etapas
    python -m Neuro_voz.test_voz --limpiar-cache # fuerza re-sintetizar

Etapas:
  1. Entorno: placa en /proc/asound, aplay, piper, modelo de voz.
  2. Precalentado: sintetiza (o reutiliza) las alertas y mide el tiempo.
  3. Las 4 alertas, completas, tal como las manda fsm.py (texto ASCII).
  4. ULTIMO GANA: a mitad de "alerta leve" llega "critico" y la corta.
  5. APAGAR_TODO: corta una alerta a la mitad (como un ACK correcto).
  6. Frase desconocida: se sintetiza en vivo y suena (con WARNING).
  7. Latencia: tiempo de ejecutar() para una alerta en cache.

Lo que se ESCUCHA lo confirma una persona: el script pregunta en cada etapa.
Usa config/config.yaml (seccion voz:) para voz, velocidad y dispositivo.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from common.contratos import ComandoActuador, TipoComandoActuador
from NeuroDrive_Core.config_loader import cargar_config
from Neuro_voz.actuador_voz import construir_actuador_voz
from Neuro_voz.alertas_predefinidas import ALERTAS

RAIZ = Path(__file__).resolve().parents[1]
C = TipoComandoActuador


def _voz(texto: str) -> ComandoActuador:
    return ComandoActuador(tipo=C.REPRODUCIR_VOZ, mensaje_voz=texto)


def _preguntar(pregunta: str, resultados: dict, etapa: str) -> None:
    try:
        r = input(f"    >> {pregunta} [S/n]: ").strip().lower()
    except EOFError:
        r = ""
    ok = r in ("", "s", "si", "sí", "y")
    resultados[etapa] = ok
    print(f"    {'[OK]' if ok else '[FAIL]'} {etapa}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prueba del modulo de voz en la Pi")
    ap.add_argument("--solo", nargs="+", type=int, help="numeros de etapa a correr")
    ap.add_argument("--limpiar-cache", action="store_true")
    args = ap.parse_args()
    etapas = set(args.solo or range(1, 8))

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = cargar_config().voz
    if not cfg.habilitada:
        print("voz.habilitada = false en config.yaml: activarla para probar."); return 1

    act = construir_actuador_voz(cfg, RAIZ)
    sint, rep = act.sintetizador, act.reproductor
    resultados: dict = {}

    print("=" * 64)
    print(f"  Neuro_voz - prueba en hardware")
    print(f"  voz={cfg.voz}  length_scale={cfg.length_scale}  dispositivo={cfg.dispositivo}")
    print("=" * 64)

    if args.limpiar_cache and sint.config.dir_cache.exists():
        shutil.rmtree(sint.config.dir_cache)
        print("Cache de voz borrada.")

    # ---------------------------------------------------------------- 1
    if 1 in etapas:
        print("\n[1] Entorno")
        checks = {
            "placa en /proc/asound/cards": rep.dispositivo_presente() is not False,
            "aplay instalado": shutil.which("aplay") is not None,
            "modelo .onnx": sint.config.ruta_modelo.is_file(),
            "config .onnx.json": sint.config.ruta_config_modelo.is_file(),
        }
        try:
            import piper  # noqa: F401
            checks["piper-tts importable"] = True
        except ImportError:
            checks["piper-tts importable"] = False
        for k, v in checks.items():
            print(f"    {'[OK]' if v else '[FAIL]'} {k}")
        resultados["1 entorno"] = all(checks.values())
        if not resultados["1 entorno"]:
            print("    Corregir el entorno antes de seguir."); return 1

    act.iniciar()
    try:
        # ------------------------------------------------------------ 2
        if 2 in etapas or 3 in etapas or 4 in etapas or 5 in etapas or 7 in etapas:
            print("\n[2] Precalentado de la cache")
            t0 = time.monotonic()
            listo = act.esperar_precalentado(120)
            dt = time.monotonic() - t0
            en_cache = [a.clave for a in ALERTAS if sint.esta_en_cache(a.texto_hablado)]
            print(f"    {len(en_cache)}/{len(ALERTAS)} alertas en cache, {dt:.2f} s"
                  f"{'' if listo else ' (TIMEOUT)'}")
            resultados["2 precalentado"] = listo and len(en_cache) == len(ALERTAS) \
                and not act.degradado
            if act.degradado:
                print(f"    Actuador DEGRADADO: {act.motivo_degradado}"); return 1

        # ------------------------------------------------------------ 3
        if 3 in etapas:
            print("\n[3] Las 4 alertas, con el texto exacto de fsm.py")
            for a in ALERTAS:
                print(f"    -> {a.clave}: \"{a.texto_hablado}\"")
                act.ejecutar(_voz(a.texto_fsm))
                rep.esperar_fin(15)
                time.sleep(0.6)
            _preguntar("Se escucharon las 4 completas, claras y bien acentuadas?",
                       resultados, "3 alertas")

        # ------------------------------------------------------------ 4
        if 4 in etapas:
            print("\n[4] ULTIMO GANA: 'critico' interrumpe a 'alerta leve'")
            act.ejecutar(_voz(ALERTAS[0].texto_fsm))
            time.sleep(0.8)
            act.ejecutar(_voz(ALERTAS[2].texto_fsm))
            rep.esperar_fin(15)
            _preguntar("Se corto 'Atencion...' y sono completo 'Detengase ahora...'?",
                       resultados, "4 ultimo gana")

        # ------------------------------------------------------------ 5
        if 5 in etapas:
            print("\n[5] APAGAR_TODO a mitad de frase")
            act.ejecutar(_voz(ALERTAS[1].texto_fsm))
            time.sleep(0.9)
            t0 = time.monotonic()
            act.apagar()
            dt = (time.monotonic() - t0) * 1000
            print(f"    apagar() tardo {dt:.0f} ms")
            time.sleep(0.5)
            _preguntar("La frase se corto en seco y no siguio sonando?",
                       resultados, "5 apagar")

        # ------------------------------------------------------------ 6
        if 6 in etapas:
            print("\n[6] Frase desconocida (sintesis en vivo)")
            texto = f"Prueba de síntesis en vivo número {int(time.time()) % 1000}."
            t0 = time.monotonic()
            act.ejecutar(_voz(texto))
            print(f"    ejecutar() volvio en {(time.monotonic() - t0) * 1000:.1f} ms")
            limite = time.monotonic() + 30
            while not rep.ocupado() and time.monotonic() < limite:
                time.sleep(0.02)
            print(f"    empezo a sonar a los {time.monotonic() - t0:.2f} s")
            rep.esperar_fin(15)
            _preguntar(f"Se escucho \"{texto}\"?", resultados, "6 desconocida")

        # ------------------------------------------------------------ 7
        if 7 in etapas:
            print("\n[7] Latencia de una alerta en cache")
            muestras = []
            for _ in range(5):
                t0 = time.monotonic()
                act.ejecutar(_voz(ALERTAS[0].texto_fsm))
                muestras.append((time.monotonic() - t0) * 1000)
                time.sleep(0.3)
                act.apagar()
                time.sleep(0.3)
            print(f"    ejecutar(): min {min(muestras):.1f} ms / "
                  f"max {max(muestras):.1f} ms (objetivo < 50 ms)")
            resultados["7 latencia"] = max(muestras) < 50
    finally:
        act.detener()

    print("\n" + "=" * 64)
    for k, v in resultados.items():
        print(f"  {'[OK]  ' if v else '[FAIL]'} {k}")
    print(f"  Reproductor: {rep.stats}")
    print(f"  Actuador:    {act.stats}")
    print("=" * 64)
    return 0 if all(resultados.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
