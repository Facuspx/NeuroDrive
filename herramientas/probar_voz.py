"""
herramientas/probar_voz.py - Comparar voces y velocidades de Piper en la Pi.

Sintetiza las alertas reales de NeuroDrive (con tildes, desde el codigo:
no pasan por la terminal) con cada combinacion voz x velocidad y las
reproduce por el WM8960, anunciando antes cual suena.

Ejemplos (desde la raiz del repo, con el .venv activo):

    # Las dos voces mexicanas, tres velocidades, las 4 alertas
    python -m herramientas.probar_voz \
        --voz es_MX-claude-high es_MX-ald-medium --velocidad 1.0 1.25 1.5

    # Una sola alerta, para comparar rapido
    python -m herramientas.probar_voz --voz es_MX-claude-high \
        --velocidad 1.2 1.35 --solo alerta_media

    # Solo medir tiempos, sin reproducir
    python -m herramientas.probar_voz --voz es_MX-claude-high --no-reproducir

Usa una cache aparte (/tmp/neuro_pruebas_voz) para no ensuciar la del modulo.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

from Neuro_voz.alertas_predefinidas import ALERTAS
from Neuro_voz.sintetizador import (
    ConfigSintesis,
    ErrorSintesis,
    MotorPiper,
    SintetizadorVoz,
)

DIR_VOCES = Path(__file__).resolve().parents[1] / "Neuro_voz" / "voces"
DIR_CACHE_PRUEBAS = Path("/tmp/neuro_pruebas_voz")
DISPOSITIVO = "plughw:CARD=wm8960soundcard"


def reproducir(ruta: Path, dispositivo: str) -> None:
    """aplay bloqueante (en la herramienta no hace falta otra cosa)."""
    r = subprocess.run(["aplay", "-q", "-D", dispositivo, str(ruta)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"    !! aplay fallo ({r.returncode}): {r.stderr.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voz", nargs="+", default=["es_MX-claude-high"],
                    help="modelos Piper (sin .onnx) dentro de Neuro_voz/voces")
    ap.add_argument("--velocidad", nargs="+", type=float, default=[1.0, 1.25, 1.5],
                    help="valores de length_scale (>1 = mas lento)")
    ap.add_argument("--solo", nargs="+", metavar="CLAVE",
                    help=f"claves de alerta: {', '.join(a.clave for a in ALERTAS)}")
    ap.add_argument("--pausa", type=float, default=0.8,
                    help="segundos de espera entre reproducciones")
    ap.add_argument("--dispositivo", default=DISPOSITIVO)
    ap.add_argument("--no-reproducir", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    alertas = [a for a in ALERTAS if not args.solo or a.clave in args.solo]
    if not alertas:
        print("Ninguna alerta coincide con --solo"); return 2

    for voz in args.voz:
        motor = MotorPiper()           # un motor por voz: el modelo carga 1 vez
        base = ConfigSintesis(voz=voz, dir_voces=DIR_VOCES,
                              dir_cache=DIR_CACHE_PRUEBAS)
        t0 = time.monotonic()
        try:
            SintetizadorVoz(base, motor).cargar_modelo()
        except ErrorSintesis as e:
            print(f"\n[{voz}] NO DISPONIBLE: {e}")
            continue
        print(f"\n[{voz}] modelo cargado en {time.monotonic() - t0:.2f} s")

        for ls in args.velocidad:
            try:
                cfg = ConfigSintesis(voz=voz, dir_voces=DIR_VOCES,
                                     dir_cache=DIR_CACHE_PRUEBAS, length_scale=ls)
            except ValueError as e:
                print(f"  velocidad {ls}: {e}"); continue
            sint = SintetizadorVoz(cfg, motor)
            print(f"  -- length_scale = {ls}")
            for a in alertas:
                t1 = time.monotonic()
                try:
                    ruta = sint.obtener_wav(a.texto_hablado)
                except ErrorSintesis as e:
                    print(f"    {a.clave}: ERROR {e}"); continue
                dt = time.monotonic() - t1
                print(f"    {a.clave:<18} sintesis {dt:5.2f} s   \"{a.texto_hablado}\"")
                if not args.no_reproducir:
                    reproducir(ruta, args.dispositivo)
                    time.sleep(args.pausa)
    return 0


if __name__ == "__main__":
    sys.exit(main())
