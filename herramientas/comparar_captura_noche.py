#!/usr/bin/env python3
"""
Comparacion de parametros de captura para conduccion nocturna.

Prueba varias combinaciones de parametros de rpicam-vid (calidad del JPEG,
tuning file del NoIR, balance de blancos, EV, medicion) con la misma
CapturaVideo que usa el programa de vision, y para cada una mide:

    - brillo medio del cuadro (0-255)
    - ruido estimado (desvio de la diferencia entre el cuadro y su version
      suavizada; mas alto = mas grano). Ojo: el JPEG a calidad 50 borra grano
      junto con el detalle del parpado, asi que "actual" puede dar menos
      ruido sin ser mejor. Comparar el ruido solo entre presets de igual
      calidad y decidir por el % de rostro.
    - % de cuadros con rostro detectado por MediaPipe, sin realce y con el
      realce CLAHE (RealceNocturno en modo "siempre")
    - FPS real

Guarda en la carpeta de salida:
    <preset>.png            un cuadro tal como sale de la captura
    <preset>_clahe.png      el mismo cuadro con el realce aplicado
    mosaico.png             todos los presets lado a lado (original | realce)
    resumen.csv             la tabla de resultados

Pensado para correr en la Raspberry Pi 5, de noche, con el conductor sentado
en su posicion y la iluminacion real de la cabina. No necesita pantalla:
funciona por SSH.

USO:
    cd ~/NeuroDrive
    python3 herramientas/comparar_captura_noche.py
    python3 herramientas/comparar_captura_noche.py --segundos 8 --salida capturas_noche
    python3 herramientas/comparar_captura_noche.py --presets q90 q90_noir

Como leer el resultado: la mejor combinacion es la que tiene mas % de rostro
con el menor ruido. Si "con realce" supera claramente a "sin realce", poner
clahe_modo: auto en config.yaml. Si ninguna combinacion pasa del 50 % de
rostro, el problema es la iluminacion IR, no los parametros.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import sys
import time
from typing import Dict, List, Optional

# Permite ejecutar el script desde la raiz del repo o desde herramientas/
_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RAIZ not in sys.path:
    sys.path.insert(0, _RAIZ)

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

import cv2
import numpy as np

from NeuroDrive_Core.config_loader import cargar_config, ConfigError
from NeuroDrive_Vision.captura_video import CapturaVideo, ErrorCaptura
from NeuroDrive_Vision.realce_nocturno import RealceNocturno


# Cada preset sobrescribe claves de la seccion vision del config.
# "actual" reproduce la captura anterior a este cambio (calidad 50 = el
# default de rpicam-vid cuando no se pasaba --quality).
PRESETS: Dict[str, Dict[str, object]] = {
    "actual": dict(captura_calidad_mjpeg=50, captura_tuning_file="",
                   captura_awb="custom", captura_awb_ganancias="1.8,1.8",
                   captura_ev=0.0, captura_metering="centre"),
    "q90": dict(captura_calidad_mjpeg=90, captura_tuning_file="",
                captura_awb="custom", captura_awb_ganancias="1.8,1.8",
                captura_ev=0.0, captura_metering="centre"),
    "q90_noir": dict(captura_calidad_mjpeg=90, captura_tuning_file="imx219_noir",
                     captura_awb="auto", captura_ev=0.0,
                     captura_metering="centre"),
    # Sin spot: con anteojos, el reflejo de los LEDs IR cae en el centro y la
    # medicion spot oscurece toda la imagen (medido el 22/12/2026).
    "q90_noir_ev": dict(captura_calidad_mjpeg=90,
                        captura_tuning_file="imx219_noir",
                        captura_awb="auto", captura_ev=0.5,
                        captura_metering="centre"),
}

# Segundos que se descartan al arrancar: el control automatico de exposicion
# tarda en estabilizarse, sobre todo con poca luz.
WARMUP_SEG = 2.5


def estimar_ruido(frame_bgr: np.ndarray) -> float:
    """Desvio de (gris - gris suavizado). Sube con el grano del sensor."""
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    dif = cv2.absdiff(gris, suave)
    return float(dif.std())


def crear_detectores():
    """Devuelve (sin_realce, con_realce) o (None, None) si falta MediaPipe."""
    try:
        from NeuroDrive_Vision.detector_rostro import DetectorRostro
    except Exception as e:  # mediapipe no instalado, etc.
        print(f"  Aviso: sin detector de rostro ({e}). Solo se mide la imagen.")
        return None, None
    sin = DetectorRostro()
    con = DetectorRostro(realce=RealceNocturno(modo="siempre"))
    sin.iniciar()
    con.iniciar()
    return sin, con


def probar_preset(nombre: str, cambios: Dict[str, object], config_base,
                  segundos: float, salida: str, det_sin, det_con) -> Optional[dict]:
    print(f"\n=== {nombre} ===")
    try:
        vision = dataclasses.replace(config_base.vision, **cambios)
    except ConfigError as e:
        print(f"  Preset invalido: {e}")
        return None
    config = dataclasses.replace(config_base, vision=vision)

    cap = CapturaVideo(config)
    try:
        cap.iniciar()
    except ErrorCaptura as e:
        print(f"  No arranco la captura: {e}")
        return None

    realce = RealceNocturno(modo="siempre")
    brillos: List[float] = []
    ruidos: List[float] = []
    rostro_sin = rostro_con = cuadros = 0
    muestra: Optional[np.ndarray] = None
    ultimo: Optional[np.ndarray] = None

    try:
        t_fin_warmup = time.time() + WARMUP_SEG
        while time.time() < t_fin_warmup and cap.activa:
            cap.leer()

        t0 = time.time()
        t_fin = t0 + segundos
        while time.time() < t_fin and cap.activa:
            frame, _ = cap.leer()
            if frame is None:
                continue
            cuadros += 1
            ultimo = frame
            brillos.append(RealceNocturno.medir_brillo(frame))
            # El ruido es caro de medir en cada cuadro: 1 de cada 5 alcanza
            if cuadros % 5 == 1:
                ruidos.append(estimar_ruido(frame))
            if muestra is None and cuadros >= 5:
                muestra = frame.copy()
            if det_sin is not None:
                if det_sin.procesar(frame).rostro_presente:
                    rostro_sin += 1
                if det_con.procesar(frame).rostro_presente:
                    rostro_con += 1
        duracion = max(1e-6, time.time() - t0)
    finally:
        modo_basico = cap.modo_basico
        tuning = cap.tuning_file or "de fabrica"
        cap.detener()
        time.sleep(0.5)           # dar tiempo a liberar la camara

    if cuadros == 0:
        print("  No llego ningun cuadro.")
        return None

    if muestra is None:
        muestra = ultimo
    cv2.imwrite(os.path.join(salida, f"{nombre}.png"), muestra)
    cv2.imwrite(os.path.join(salida, f"{nombre}_clahe.png"), realce.realzar_bgr(muestra))

    fila = {
        "preset": nombre,
        "calidad": vision.captura_calidad_mjpeg,
        "awb": vision.captura_awb,
        "tuning": tuning,
        "ev": vision.captura_ev,
        "metering": vision.captura_metering,
        "modo_basico": modo_basico,
        "cuadros": cuadros,
        "fps": round(cuadros / duracion, 1),
        "brillo": round(float(np.mean(brillos)), 1),
        "ruido": round(float(np.mean(ruidos)), 2) if ruidos else "",
        "rostro_sin_realce_%": round(100.0 * rostro_sin / cuadros, 1) if det_sin else "",
        "rostro_con_realce_%": round(100.0 * rostro_con / cuadros, 1) if det_con else "",
        "_muestra": muestra,
    }
    print(f"  {cuadros} cuadros, {fila['fps']} FPS, brillo {fila['brillo']}, "
          f"ruido {fila['ruido']}, tuning {tuning}"
          + (" (MODO BASICO: flags avanzados rechazados)" if modo_basico else ""))
    if det_sin is not None:
        print(f"  Rostro: {fila['rostro_sin_realce_%']} % sin realce, "
              f"{fila['rostro_con_realce_%']} % con realce")
    return fila


def armar_mosaico(filas: List[dict], ruta: str) -> None:
    """Una fila por preset: original | realce, con el nombre y los numeros."""
    realce = RealceNocturno(modo="siempre")
    renglones = []
    for f in filas:
        m = cv2.resize(f["_muestra"], (480, 360), interpolation=cv2.INTER_AREA)
        c = realce.realzar_bgr(m)
        renglon = np.hstack([m, c])
        texto = f"{f['preset']}  brillo {f['brillo']}  ruido {f['ruido']}  "
        if f["rostro_sin_realce_%"] != "":
            texto += (f"rostro {f['rostro_sin_realce_%']}% / "
                      f"c/realce {f['rostro_con_realce_%']}%")
        cv2.rectangle(renglon, (0, 0), (renglon.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(renglon, texto, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        renglones.append(renglon)
    cv2.imwrite(ruta, np.vstack(renglones))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--segundos", type=float, default=6.0,
                    help="segundos de medicion por preset (default 6)")
    ap.add_argument("--salida", default="capturas_noche",
                    help="carpeta donde guardar imagenes y resumen")
    ap.add_argument("--presets", nargs="+", choices=list(PRESETS),
                    default=list(PRESETS), help="presets a probar")
    ap.add_argument("--sin-detector", action="store_true",
                    help="no correr MediaPipe (solo imagen, mas rapido)")
    args = ap.parse_args()

    if args.segundos <= 0:
        print("--segundos debe ser > 0")
        return 2

    os.makedirs(args.salida, exist_ok=True)
    config_base = cargar_config()

    det_sin = det_con = None
    if not args.sin_detector:
        det_sin, det_con = crear_detectores()

    filas: List[dict] = []
    try:
        for nombre in args.presets:
            # Cada preset arranca el seguimiento de cero
            if det_sin is not None:
                det_sin.detener(); det_sin.iniciar()
                det_con.detener(); det_con.iniciar()
            fila = probar_preset(nombre, PRESETS[nombre], config_base,
                                 args.segundos, args.salida, det_sin, det_con)
            if fila is not None:
                filas.append(fila)
    except KeyboardInterrupt:
        print("\nInterrumpido: se guarda lo medido hasta aca.")
    finally:
        for d in (det_sin, det_con):
            if d is not None:
                d.detener()

    if not filas:
        print("\nNingun preset produjo cuadros. Revisar la camara con "
              "herramientas/diagnostico_camara.py")
        return 1

    columnas = [k for k in filas[0] if not k.startswith("_")]
    ruta_csv = os.path.join(args.salida, "resumen.csv")
    with open(ruta_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    armar_mosaico(filas, os.path.join(args.salida, "mosaico.png"))

    print("\n" + "=" * 78)
    print(f"{'preset':<18}{'brillo':>8}{'ruido':>8}{'fps':>6}"
          f"{'rostro %':>10}{'c/realce %':>12}  tuning")
    for f in filas:
        print(f"{f['preset']:<18}{f['brillo']:>8}{str(f['ruido']):>8}{f['fps']:>6}"
              f"{str(f['rostro_sin_realce_%']):>10}{str(f['rostro_con_realce_%']):>12}"
              f"  {f['tuning']}")
    print("=" * 78)
    print(f"Resultados en {os.path.abspath(args.salida)}/ (resumen.csv, mosaico.png)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
