"""
test_hud_vision.py - Tests funcionales del HUD de vision (hud_vision.py).

Ejecutar:
    cd ~/NeuroDrive
    python -m NeuroDrive_Vision.tests.test_hud_vision

    # Ademas guarda capturas PNG del HUD para mirarlas:
    python -m NeuroDrive_Vision.tests.test_hud_vision --guardar capturas_hud

    # Y abre una ventana con una demo animada (datos sinteticos, q para salir):
    python -m NeuroDrive_Vision.tests.test_hud_vision --demo

Todos los tests son sin hardware (no usan camara ni MediaPipe):
   1. Topologia de la malla: indices validos y contornos sobre aristas reales
   2. Construccion por defecto: fondo 1280x720 uint8
   3. Parametros invalidos fallan con ValueError
   4. Render sin ningun dato (todo None)
   5. Render con datos completos
   6. Datos con NaN, inf y None no rompen el render
   7. Puntos de rostro incompletos o con NaN
   8. Manos malformadas
   9. Barra de pitch: neutro apagada, cabeza abajo enciende la mitad inferior
  10. Barra de EAR: ojo bien abierto llena la barra
  11. Eventos: microsuenio, bostezo, frote y cabeceo (flanco, una sola vez)
  12. Rostro perdido mas de 2 s se registra una sola vez
  13. Otros tamanios: 800x480 (pantalla 7") y 1920x1080
  14. Sin fuente TrueType cae a Hershey y sigue dibujando
  15. Tiempo de render (mediana) < 25 ms
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from types import SimpleNamespace as NS

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2
import numpy as np

from NeuroDrive_Vision import hud_vision
from NeuroDrive_Vision import malla_canonica as malla
from NeuroDrive_Vision.hud_vision import HudVision, APAGADO, ROJO, CIAN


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


# =============================================================================
# Datos sinteticos
# =============================================================================

_CANONICOS = np.asarray(malla.PUNTOS_CANONICOS, dtype=np.float32)


def puntos_sinteticos(cx=320.0, cy=240.0, escala=11.0, yaw=0.0, pitch=0.0,
                      roll=0.0) -> np.ndarray:
    """
    468 landmarks en pixeles a partir del modelo canonico, girado y
    proyectado (proyeccion ortografica, alcanza para dibujar).
    """
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll))
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    p = _CANONICOS @ (rz @ rx @ ry).T
    return np.stack([cx + p[:, 0] * escala, cy - p[:, 1] * escala], axis=1).astype(np.int32)


def datos_completos(ts=0.0, pitch=5.0, ear=0.30, mar=0.2, **extra):
    rostro = NS(rostro_presente=True, puntos_pixeles=puntos_sinteticos(),
                tiempo_procesamiento_ms=30.0)
    cabeza = NS(valido=True, pitch_deg=pitch, yaw_deg=-9.0, roll_deg=1.0)
    ojos = NS(valido=True, ear_izq=ear, ear_der=ear, ojos_cerrados=ear < 0.2,
              perclos=0.05, parpadeos_por_minuto=15.0, evento_parpadeo="",
              duracion_parpadeo_ms=0.0)
    boca = NS(valido=True, mar=mar, boca_abierta=mar > 0.6, evento_bostezo=False,
              duracion_bostezo_ms=0.0)
    mano = [(300 + 5 * k, 300 - 6 * k) for k in range(21)]
    frote = NS(valido=True, manos_detectadas=1, frote_en_curso=False,
               evento_frote_iniciado=False, landmarks_manos=[mano])
    for k, v in extra.items():
        for obj in (rostro, cabeza, ojos, boca, frote):
            if hasattr(obj, k):
                setattr(obj, k, v)
    return rostro, cabeza, ojos, boca, frote


def nuevo_hud(**kw) -> HudVision:
    base = dict(pitch_neutro=5.0, yaw_neutro=-9.0, roll_neutro=1.0, ear_base=0.31,
                umbral_ear_cierre=0.20, umbral_ear_apertura=0.26, umbral_mar=0.6)
    base.update(kw)
    return HudVision(**base)


def _es_color(px, color, tol=12) -> bool:
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(px, color))


# =============================================================================
# Tests
# =============================================================================

print("\n--- Malla y construccion ---")


@_test("Topologia de la malla: indices validos y contornos sobre aristas reales")
def _():
    assert len(malla.ARISTAS_MALLA) == 1365, len(malla.ARISTAS_MALLA)
    assert len(malla.PUNTOS_CANONICOS) == 468
    aristas = {tuple(sorted(e)) for e in malla.ARISTAS_MALLA}
    assert all(0 <= i < 468 and 0 <= j < 468 for i, j in malla.ARISTAS_MALLA)
    listas = ((malla.CONTORNO_ROSTRO,) + malla.OJO_IMG_IZQ + malla.OJO_IMG_DER +
              malla.LABIOS_EXTERIOR + malla.LABIOS_INTERIOR + malla.CEJAS)
    for poly in listas:
        for a, b in zip(poly, poly[1:]):
            assert tuple(sorted((a, b))) in aristas, f"({a},{b}) no es arista"


@_test("Construccion por defecto: fondo 1280x720 uint8")
def _():
    h = HudVision()
    assert h._fondo.shape == (720, 1280, 3) and h._fondo.dtype == np.uint8


@_test("Parametros invalidos fallan con ValueError")
def _():
    for kw in (dict(ancho=320, alto=240), dict(ancho=720, alto=1280),
               dict(ear_base=0.0), dict(ear_base=float("nan")),
               dict(umbral_pitch=-1), dict(umbral_mar=0)):
        try:
            HudVision(**kw)
            raise AssertionError(f"deberia fallar con {kw}")
        except ValueError:
            pass


print("\n--- Robustez del render ---")


@_test("Render sin ningun dato (todo None)")
def _():
    h = nuevo_hud()
    img = h.render(None, None, None, None, None, ts=1.0)
    assert img.shape == (720, 1280, 3) and h.fallos_render == 0
    img = h.render(NS(rostro_presente=False, puntos_pixeles=None), ts=1.1)
    assert h.fallos_render == 0


@_test("Render con datos completos")
def _():
    h = nuevo_hud()
    vacio = h.render(None, ts=1.0).copy()
    img = h.render(*datos_completos(), fps=15, cabeceos_contados=1,
                   progreso_cabeceo=0.4, stats_mq={"mensajes_enviados": 10}, ts=1.1)
    assert h.fallos_render == 0
    c = img[h.cy - 40:h.cy + 40, h.cx - 40:h.cx + 40]
    v = vacio[h.cy - 40:h.cy + 40, h.cx - 40:h.cx + 40]
    assert np.abs(c.astype(int) - v.astype(int)).sum() > 0, "la mascara no se dibujo"


@_test("Datos con NaN, inf y None no rompen el render")
def _():
    h = nuevo_hud()
    r, c, o, b, f = datos_completos()
    c.pitch_deg, c.yaw_deg, c.roll_deg = float("nan"), float("inf"), None
    o.ear_izq, o.perclos, o.parpadeos_por_minuto = float("nan"), None, float("-inf")
    b.mar = "x"
    f.manos_detectadas = None
    h.render(r, c, o, b, f, fps=float("nan"), progreso_cabeceo=float("nan"),
             cabeceos_contados=None, stats_mq={"mensajes_enviados": None}, ts=2.0)
    assert h.fallos_render == 0, h.fallos_render


@_test("Puntos de rostro incompletos o con NaN")
def _():
    h = nuevo_hud()
    for pts in (np.zeros((10, 2)), np.full((468, 2), np.nan), np.zeros((468, 2)),
                np.zeros((0,)), [[1, 2]] * 468, puntos_sinteticos(escala=5000)):
        h.render(NS(rostro_presente=True, puntos_pixeles=pts), ts=3.0)
    assert h.fallos_render == 0, h.fallos_render


@_test("Manos malformadas")
def _():
    h = nuevo_hud()
    r = NS(rostro_presente=True, puntos_pixeles=puntos_sinteticos())
    for manos in (None, [], [[]], [[(1, 2)] * 5], [None], ["abc"],
                  [[(float("nan"), 0)] * 21], [[(1, 2, 3)] * 21]):
        h.render(r, datos_frote=NS(landmarks_manos=manos, manos_detectadas=1), ts=4.0)
    assert h.fallos_render == 0, h.fallos_render


print("\n--- Barras de nivel ---")


def _px_segmento(h, x_barra, arriba: bool, bidir=True):
    """Pixel en el centro del primer segmento por arriba/abajo del cero."""
    y0, y1, w = h._geom_barra()
    if bidir:
        ym = (y0 + y1) / 2
        paso = (ym - y0) / (h.SEGMENTOS // 2)
        y = int(ym - paso * 0.5) if arriba else int(ym + paso * 0.5)
    else:
        paso = (y1 - y0) / h.SEGMENTOS
        y = int(y0 + paso * 0.6)
    return h._lienzo[y, x_barra + w // 2]


@_test("Barra de pitch: neutro apagada, cabeza abajo enciende la mitad inferior")
def _():
    h = nuevo_hud()
    xb = h._x_barras_der()[0]
    h.render(*datos_completos(pitch=5.0), ts=5.0)          # = neutro
    assert _es_color(_px_segmento(h, xb, True), APAGADO)
    assert _es_color(_px_segmento(h, xb, False), APAGADO)
    h2 = nuevo_hud()
    h2.render(*datos_completos(pitch=5.0 + 22.0), ts=5.0)  # 22 grados abajo
    assert _es_color(_px_segmento(h2, xb, False), ROJO), _px_segmento(h2, xb, False)
    assert _es_color(_px_segmento(h2, xb, True), APAGADO)


@_test("Barra de EAR: ojo bien abierto llena la barra")
def _():
    h = nuevo_hud()
    h.render(*datos_completos(ear=0.40), ts=6.0)
    xb = h._x_barras_izq()[0]
    assert _es_color(_px_segmento(h, xb, True, bidir=False), CIAN)
    h2 = nuevo_hud()
    h2.render(*datos_completos(ear=0.05), ts=6.0)
    assert _es_color(_px_segmento(h2, xb, True, bidir=False), APAGADO)


print("\n--- Eventos ---")


@_test("Eventos: microsuenio, bostezo, frote y cabeceo (flanco, una sola vez)")
def _():
    h = nuevo_hud()
    r, c, o, b, f = datos_completos()
    o.evento_parpadeo, o.duracion_parpadeo_ms = "microsueño", 900
    h.render(r, c, o, b, f, ts=10.0)
    o.evento_parpadeo = ""
    b.evento_bostezo, b.duracion_bostezo_ms = True, 2500
    h.render(r, c, o, b, f, ts=10.1)
    b.evento_bostezo = False
    f.evento_frote_iniciado = True
    h.render(r, c, o, b, f, ts=10.2)
    f.evento_frote_iniciado = False
    for k in range(10):
        h.render(r, c, o, b, f, cabeceo_en_curso=True, ts=10.3 + k * 0.1)
    ev = h.eventos
    assert ev[0] == "CABECEO" and ev.count("CABECEO") == 1, ev
    assert "FROTE DE OJOS" in ev and "BOSTEZO 2.5 s" in ev, ev
    assert any(e.startswith("MICROSUEÑO 900") for e in ev), ev
    assert h.fallos_render == 0


@_test("Rostro perdido mas de 2 s se registra una sola vez")
def _():
    h = nuevo_hud()
    for k in range(60):
        h.render(NS(rostro_presente=False, puntos_pixeles=None), ts=20.0 + k * 0.1)
    assert h.eventos.count("ROSTRO PERDIDO") == 1, h.eventos


print("\n--- Tamanios, fuentes y rendimiento ---")


@_test("Otros tamanios: 800x480 (pantalla 7\") y 1920x1080")
def _():
    for (w, hh) in ((800, 480), (1920, 1080), (1024, 600)):
        h = nuevo_hud(ancho=w, alto=hh)
        img = h.render(*datos_completos(), ts=1.0)
        assert img.shape == (hh, w, 3) and h.fallos_render == 0


@_test("Sin fuente TrueType cae a Hershey y sigue dibujando")
def _():
    orig = hud_vision._FUENTES_CANDIDATAS
    try:
        hud_vision._FUENTES_CANDIDATAS = ()
        h = nuevo_hud(ruta_fuente="/no/existe.ttf")
        assert not h._txt.usa_truetype
        r, c, o, b, f = datos_completos()
        o.evento_parpadeo = "microsueño"          # texto con enie
        h.render(r, c, o, b, f, ts=1.0)
        assert h.fallos_render == 0
    finally:
        hud_vision._FUENTES_CANDIDATAS = orig


@_test("Tiempo de render (mediana) < 25 ms")
def _():
    h = nuevo_hud()
    datos = datos_completos()
    tiempos = []
    for k in range(60):
        t0 = time.perf_counter()
        h.render(*datos, fps=15, ts=k / 15)
        tiempos.append((time.perf_counter() - t0) * 1000)
    med = float(np.median(tiempos[5:]))
    print(f"         mediana: {med:.1f} ms por frame")
    assert med < 25.0, f"{med:.1f} ms"


# =============================================================================
# Capturas y demo
# =============================================================================

def _secuencia_demo(h: HudVision, t: float):
    """Datos sinteticos animados: parpadeos, bostezo, cabeceo cada tanto."""
    ciclo = t % 20.0
    pitch = 5.0 + (22.0 if 12.0 < ciclo < 14.5 else 6.0 * math.sin(t * 0.7))
    ear = 0.05 if (t % 4.0) < 0.15 else 0.30 + 0.02 * math.sin(t * 3)
    mar = 0.75 if 6.0 < ciclo < 8.5 else 0.25 + 0.05 * math.sin(t * 2)
    r, c, o, b, f = datos_completos(pitch=pitch, ear=ear, mar=mar)
    c.yaw_deg = -9.0 + 15 * math.sin(t * 0.4)
    c.roll_deg = 1.0 + 8 * math.sin(t * 0.3)
    r.puntos_pixeles = puntos_sinteticos(cx=320 + 15 * math.sin(t * 0.5),
                                         yaw=c.yaw_deg + 9.0, pitch=-(pitch - 5.0),
                                         roll=-(c.roll_deg - 1.0))
    o.perclos = 0.06 + 0.05 * math.sin(t * 0.1) ** 2
    o.evento_parpadeo = "normal" if abs((t % 4.0) - 0.16) < 0.04 else ""
    # un solo frame de evento por ciclo (como el analizador real)
    b.evento_bostezo = 8.5 <= ciclo < 8.5 + 1.0 / 15.0
    b.duracion_bostezo_ms = 2500
    cabeceo = 12.0 + 1.2 < ciclo < 14.5
    prog = _recortar01((ciclo - 12.0) / 1.2) if 12.0 < ciclo < 14.5 else 0.0
    return (r, c, o, b, f), cabeceo, prog


def _recortar01(v):
    return max(0.0, min(1.0, v))


def guardar_capturas(carpeta: str) -> None:
    os.makedirs(carpeta, exist_ok=True)
    for (w, hh) in ((1280, 720), (800, 480)):
        h = nuevo_hud(ancho=w, alto=hh)
        for k in range(int(13.5 * 15)):
            t = k / 15
            datos, cab, prog = _secuencia_demo(h, t)
            img = h.render(*datos, fps=15, cabeceo_en_curso=cab, progreso_cabeceo=prog,
                           cabeceos_contados=1 if t > 13.4 else 0, ts=t)
        ruta = os.path.join(carpeta, f"hud_{w}x{hh}.png")
        cv2.imwrite(ruta, img)
        print(f"  captura: {ruta}")


def demo() -> None:
    h = nuevo_hud()
    t0 = time.monotonic()
    cabeceos = 0
    previo = False
    while True:
        t = time.monotonic() - t0
        datos, cab, prog = _secuencia_demo(h, t)
        if cab and not previo:
            cabeceos += 1
        previo = cab
        img = h.render(*datos, fps=15, cabeceo_en_curso=cab, progreso_cabeceo=prog,
                       cabeceos_contados=cabeceos)
        cv2.imshow("NeuroDrive - HUD (demo)", img)
        if (cv2.waitKey(66) & 0xFF) == ord("q"):
            break
    cv2.destroyAllWindows()


# =============================================================================
# Resumen
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--guardar", metavar="CARPETA", help="guardar capturas PNG del HUD")
    ap.add_argument("--demo", action="store_true", help="ventana con demo animada")
    args = ap.parse_args()

    print("\n--- Resumen ---")
    exitos = sum(1 for _, ok, _ in _resultados if ok)
    total = len(_resultados)
    print(f"Tests pasados: {exitos}/{total}")

    if args.guardar:
        guardar_capturas(args.guardar)
    if args.demo:
        demo()

    if exitos < total:
        print("\nFALLAS:")
        for nombre, ok, msg in _resultados:
            if not ok:
                print(f"  [FAIL] {nombre}: {msg}")
        sys.exit(1)
    print("\nTodos los tests pasaron.")
