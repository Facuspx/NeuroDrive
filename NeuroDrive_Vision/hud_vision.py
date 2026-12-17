"""
hud_vision.py - Interfaz HUD futurista de NeuroDrive Vision.

Reemplaza la vieja "ventana de malla" (fondo negro con puntos) por un panel
estilo HUD:

  - Centro: la mascara facial (468 puntos + malla de lineas) dentro de un
    reticulo de anillos, con el anillo interior girando.
  - Izquierda: OJOS y BOCA. Barras de nivel segmentadas para el EAR de cada
    ojo y el MAR, con las marcas de umbral, y medidores circulares de
    PERCLOS y parpadeos por minuto. Debajo, luces de eventos.
  - Derecha: POSTURA. Una barra por eje (pitch, yaw, roll) con el CERO en la
    postura neutra calibrada: la barra se llena hacia arriba o hacia abajo
    segun cuanto se aparta la cabeza del neutro, y cambia de color al
    acercarse al umbral. Ademas un horizonte artificial y el progreso del
    cabeceo.
  - Pie: registro de los ultimos eventos y estado general.

Este modulo SOLO DIBUJA. No toma decisiones ni modifica los datos que
recibe: la deteccion oficial sigue siendo del Core.

Rendimiento (pensado para Raspberry Pi 5):
  - Todo lo que no cambia (fondo, anillos, marcos, rotulos, brillo) se
    dibuja UNA vez en el constructor. Cada frame copia ese fondo y dibuja
    encima solo lo dinamico.
  - Ningun desenfoque por frame. El "brillo" de las lineas se simula con un
    trazo grueso oscuro debajo de uno fino claro.
  - Los textos con fuente TrueType se rasterizan una vez y se guardan en
    cache (los valores numericos se repiten mucho).
  - Si no hay Pillow o no se encuentra ninguna fuente, cae a las fuentes
    Hershey de OpenCV: se ve menos lindo pero funciona igual.

Uso:
    hud = HudVision(pitch_neutro=5.1, yaw_neutro=-9.5, roll_neutro=0.5,
                    ear_base=0.31, umbral_ear_cierre=0.20,
                    umbral_ear_apertura=0.26, umbral_mar=0.6)
    lienzo = hud.render(datos_rostro, datos_cabeza, datos_ojos,
                        datos_boca, datos_frote, fps=14.8)
    cv2.imshow("NeuroDrive - HUD", lienzo)

El arreglo que devuelve render() se reutiliza en el frame siguiente: si hace
falta guardarlo, copiarlo (cv2.imshow y cv2.imwrite ya copian).

Test:
    python -m NeuroDrive_Vision.tests.test_hud_vision
"""

from __future__ import annotations

import logging
import math
import os
import time
import unicodedata
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from NeuroDrive_Vision import malla_canonica as malla

_log = logging.getLogger("NeuroDrive.HudVision")


# =============================================================================
# Paleta (BGR). Misma paleta que el logo y la tapa.
# =============================================================================

FONDO = (23, 11, 5)            # #050B17
NAVY = (51, 27, 11)            # #0B1B33
CIAN = (238, 211, 34)          # #22D3EE
CIAN_OSC = (110, 95, 18)
CIAN_TENUE = (70, 58, 14)
AZUL = (246, 130, 59)          # #3B82F6
BLANCO = (245, 245, 240)
GRIS = (150, 140, 125)
AMBAR = (36, 191, 251)         # #FBBF24
ROJO = (94, 63, 244)           # #F43F5E
VIOLETA = (250, 139, 167)      # #A78BFA (manos)
APAGADO = (58, 40, 22)         # segmento de barra sin encender

# Fuentes candidatas (la primera que exista). Raspberry Pi OS trae DejaVu.
_FUENTES_CANDIDATAS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)
_FUENTES_NEGRITA = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
    "C:/Windows/Fonts/consolab.ttf",
)


def _finito(v, defecto: float = 0.0) -> float:
    """Convierte a float y reemplaza NaN/inf/None por un valor seguro."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return defecto
    return f if math.isfinite(f) else defecto


def _recortar(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _ascii(texto: str) -> str:
    """Quita tildes y enies para las fuentes Hershey (solo ASCII)."""
    return (unicodedata.normalize("NFKD", texto)
            .encode("ascii", "ignore").decode("ascii"))


# =============================================================================
# Texto con cache
# =============================================================================

class _Texto:
    """
    Dibuja texto con fuente TrueType (Pillow) cacheado como mascara alfa.
    Si Pillow o la fuente no estan, usa cv2.putText (Hershey).
    """

    MAX_CACHE = 600

    def __init__(self, ruta_fuente: Optional[str] = None) -> None:
        self._cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._fuentes: dict = {}
        self._ruta = None
        self._ruta_negrita = None
        try:
            from PIL import Image, ImageDraw, ImageFont  # noqa: F401
            self._pil = (Image, ImageDraw, ImageFont)
        except Exception:
            self._pil = None
        if self._pil is not None:
            candidatas = ([ruta_fuente] if ruta_fuente else []) + list(_FUENTES_CANDIDATAS)
            self._ruta = next((r for r in candidatas if r and os.path.isfile(r)), None)
            self._ruta_negrita = next(
                (r for r in _FUENTES_NEGRITA if os.path.isfile(r)), self._ruta)
        if self._ruta is None:
            _log.info("HUD: sin fuente TrueType, se usan fuentes Hershey")

    @property
    def usa_truetype(self) -> bool:
        return self._ruta is not None

    def _fuente(self, tam: int, negrita: bool):
        clave = (tam, negrita)
        f = self._fuentes.get(clave)
        if f is None:
            ruta = self._ruta_negrita if negrita else self._ruta
            f = self._pil[2].truetype(ruta, tam)
            self._fuentes[clave] = f
        return f

    def _mascara(self, texto: str, tam: int, negrita: bool):
        clave = (texto, tam, negrita)
        m = self._cache.get(clave)
        if m is not None:
            self._cache.move_to_end(clave)
            return m
        Image, ImageDraw, _ = self._pil
        fuente = self._fuente(tam, negrita)
        x0, y0, x1, y1 = fuente.getbbox(texto)
        ancho = max(1, x1 - min(0, x0) + 2)
        alto_asc, alto_desc = fuente.getmetrics()
        alto = max(1, alto_asc + alto_desc)
        img = Image.new("L", (ancho, alto), 0)
        ImageDraw.Draw(img).text((-min(0, x0), 0), texto, font=fuente, fill=255)
        arr = np.asarray(img, dtype=np.uint8)
        m = (arr, alto_asc)
        self._cache[clave] = m
        if len(self._cache) > self.MAX_CACHE:
            self._cache.popitem(last=False)
        return m

    def medir(self, texto: str, tam: int, negrita: bool = False) -> Tuple[int, int]:
        if self._ruta is not None:
            arr, _ = self._mascara(texto, tam, negrita)
            return arr.shape[1], arr.shape[0]
        escala = tam / 30.0
        (w, h), b = cv2.getTextSize(_ascii(texto), cv2.FONT_HERSHEY_SIMPLEX,
                                    escala, 2 if negrita else 1)
        return w, h + b

    def poner(self, img: np.ndarray, texto: str, x: int, y: int, tam: int,
              color, negrita: bool = False, ancla: str = "lt") -> None:
        """
        Dibuja texto. (x, y) es el punto de anclaje:
          ancla[0] in l/m/r (izquierda, medio, derecha)
          ancla[1] in t/m/b (arriba, medio, abajo)
        """
        if not texto:
            return
        w, h = self.medir(texto, tam, negrita)
        if ancla[0] == "m":
            x -= w // 2
        elif ancla[0] == "r":
            x -= w
        if ancla[1] == "m":
            y -= h // 2
        elif ancla[1] == "b":
            y -= h
        x, y = int(x), int(y)

        if self._ruta is None:
            cv2.putText(img, _ascii(texto), (x, y + int(h * 0.8)),
                        cv2.FONT_HERSHEY_SIMPLEX, tam / 30.0, color,
                        2 if negrita else 1, cv2.LINE_AA)
            return

        arr, _ = self._mascara(texto, tam, negrita)
        H, W = img.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + arr.shape[1]), min(H, y + arr.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        a = arr[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.uint16)[..., None]
        roi = img[y0:y1, x0:x1]
        col = np.array(color, dtype=np.uint16)
        roi[:] = ((roi.astype(np.uint16) * (255 - a) + col * a) // 255).astype(np.uint8)


# =============================================================================
# Estado interno de eventos
# =============================================================================

@dataclass
class _Evento:
    ts: float
    texto: str
    color: tuple


class HudVision:
    """
    Construye la ventana HUD. Instanciar una vez y llamar a render() en cada
    frame. No es thread-safe (pensado para el loop de la vision).
    """

    # Tamanio de referencia del disenio; todo escala con el alto.
    _REF_ALTO = 720

    # Segmentos de las barras de nivel
    SEGMENTOS = 22

    # Constantes de tiempo del suavizado visual (segundos)
    TAU_VALORES = 0.08
    TAU_ESCALA = 0.30

    # Cuanto queda encendida una luz de evento (s)
    DURACION_LUZ = 1.5
    # Cuanto dura el destello de alerta en el borde (s)
    DURACION_ALERTA = 2.5

    def __init__(
        self,
        ancho: int = 1280,
        alto: int = 720,
        *,
        pitch_neutro: float = 0.0,
        yaw_neutro: float = 0.0,
        roll_neutro: float = 0.0,
        umbral_pitch: float = 15.0,
        umbral_yaw: float = 35.0,
        umbral_roll: float = 20.0,
        ear_base: float = 0.30,
        umbral_ear_cierre: Optional[float] = None,
        umbral_ear_apertura: Optional[float] = None,
        umbral_mar: float = 0.6,
        ruta_fuente: Optional[str] = None,
    ) -> None:
        ancho, alto = int(ancho), int(alto)
        if ancho < 640 or alto < 360:
            raise ValueError(f"HUD demasiado chico: {ancho}x{alto} (minimo 640x360)")
        if ancho < alto:
            raise ValueError("El HUD esta pensado apaisado (ancho >= alto)")
        ear_base = _finito(ear_base)
        if ear_base <= 0.0:
            raise ValueError(f"ear_base debe ser > 0 (recibido {ear_base})")
        for nombre, v in (("umbral_pitch", umbral_pitch), ("umbral_yaw", umbral_yaw),
                          ("umbral_roll", umbral_roll), ("umbral_mar", umbral_mar)):
            if not _finito(v) > 0.0:
                raise ValueError(f"{nombre} debe ser > 0 (recibido {v})")

        self.ancho, self.alto = ancho, alto
        self.s = alto / self._REF_ALTO
        self.neutros = (_finito(pitch_neutro), _finito(yaw_neutro), _finito(roll_neutro))
        self.umbrales_cabeza = (float(umbral_pitch), float(umbral_yaw), float(umbral_roll))
        # Rango visible de cada barra: un poco mas que el umbral
        self.rangos_cabeza = tuple(max(20.0, u * 1.6) for u in self.umbrales_cabeza)
        self.ear_base = ear_base
        self.umbral_ear_cierre = _finito(umbral_ear_cierre, ear_base * 0.65) or ear_base * 0.65
        self.umbral_ear_apertura = _finito(umbral_ear_apertura, ear_base * 0.84) or ear_base * 0.84
        self.umbral_mar = float(umbral_mar)
        # Escala completa de las barras
        self.ear_max = ear_base * 1.25
        self.mar_max = self.umbral_mar * 1.5

        self._txt = _Texto(ruta_fuente)

        # Geometria
        S = self._S
        self.cx = ancho // 2
        self.cy = S(382)
        # En pantallas menos anchas que 16:9 (p. ej. la de 7" de 800x480) los
        # paneles laterales ocupan proporcionalmente mas: se achica el
        # reticulo central para que no se pisen.
        fc = _recortar((ancho / 2 - S(350)) / S(290), 0.6, 1.0)
        self.r_ext = int(S(282) * fc)
        self.r_tejas = int(S(256) * fc)
        self.r_ticks = int(S(236) * fc)
        self.r_giro = int(S(220) * fc)
        self.r_mascara = int(S(182) * fc)

        # Estado de suavizado
        self._ts_prev: Optional[float] = None
        self._suav: dict = {}
        self._picos: dict = {}
        self._escala_mascara: Optional[float] = None
        self._angulo_giro = 0.0

        # Eventos
        self._eventos: deque = deque(maxlen=5)
        self._luces: dict = {}             # nombre -> ts del ultimo encendido
        self._ts_alerta = -1e9
        self._color_alerta = ROJO
        self._cabeceo_prev = False
        self._ts_sin_rostro: Optional[float] = None
        self._aviso_rostro_perdido = False
        self._fallos_render = 0

        # Aristas como arreglo para indexar en bloque
        self._aristas = np.asarray(malla.ARISTAS_MALLA, dtype=np.int32)
        self._contorno = np.asarray(malla.CONTORNO_ROSTRO, dtype=np.int32)
        self._indices_ear = np.asarray(
            (33, 160, 158, 133, 153, 144, 263, 387, 385, 362, 380, 373), dtype=np.int32)

        self._fondo = self._construir_fondo()
        self._lienzo = self._fondo.copy()

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _S(self, v: float) -> int:
        return int(round(v * self.s))

    def _x_der(self, v: float) -> int:
        """Coordenada x medida desde el borde derecho (disenio en 1280)."""
        return self.ancho - self._S(1280 - v)

    def _suavizar(self, clave: str, objetivo: float, dt: float, tau: float) -> float:
        prev = self._suav.get(clave)
        if prev is None or dt <= 0:
            v = objetivo
        else:
            a = 1.0 - math.exp(-dt / tau)
            v = prev + (objetivo - prev) * a
        self._suav[clave] = v
        return v

    def _pico(self, clave: str, valor: float, dt: float) -> float:
        """Marca de pico que cae lentamente (como un vumetro)."""
        p = self._picos.get(clave, 0.0)
        p = max(valor, p - dt * 0.35)
        self._picos[clave] = p
        return p

    # ------------------------------------------------------------------
    # Fondo estatico
    # ------------------------------------------------------------------

    def _construir_fondo(self) -> np.ndarray:
        W, H, S = self.ancho, self.alto, self._S
        fondo = np.empty((H, W, 3), dtype=np.uint8)
        fondo[:] = FONDO

        # Vineta radial: mas claro (navy) en el centro
        yy, xx = np.ogrid[0:H, 0:W]
        d = np.sqrt(((xx - self.cx) / (W * 0.55)) ** 2 + ((yy - self.cy) / (H * 0.75)) ** 2)
        t = np.clip(1.0 - d, 0.0, 1.0)[..., None] ** 1.6
        fondo[:] = (np.array(FONDO, np.float32) * (1 - t) +
                    np.array(NAVY, np.float32) * t).astype(np.uint8)

        # Grilla de puntos tenue
        paso = max(8, S(24))
        fondo[paso // 2::paso, paso // 2::paso] = (60, 42, 20)

        # Capa de elementos "luminosos" (se le agrega brillo una sola vez)
        capa = np.zeros_like(fondo)
        cx, cy = self.cx, self.cy

        # Anillo exterior partido
        for a0 in range(0, 360, 90):
            cv2.ellipse(capa, (cx, cy), (self.r_ext, self.r_ext), 0,
                        a0 + 8, a0 + 72, CIAN_OSC, 1, cv2.LINE_AA)
            cv2.ellipse(capa, (cx, cy), (self.r_ext + S(6), self.r_ext + S(6)), 0,
                        a0 + 30, a0 + 50, CIAN, max(1, S(2)), cv2.LINE_AA)
        # Nodos a 45 grados
        for a in (45, 135, 225, 315):
            px = int(cx + math.cos(math.radians(a)) * self.r_ext)
            py = int(cy + math.sin(math.radians(a)) * self.r_ext)
            cv2.circle(capa, (px, py), S(11), (25, 18, 8), -1, cv2.LINE_AA)
            cv2.circle(capa, (px, py), S(11), CIAN, 1, cv2.LINE_AA)

        # Anillo de tejas (segmentos)
        n_tejas = 40
        for i in range(n_tejas):
            a0 = i * 360 / n_tejas + 1.2
            a1 = (i + 1) * 360 / n_tejas - 1.2
            cv2.ellipse(capa, (cx, cy), (self.r_tejas, self.r_tejas), 0, a0, a1,
                        (60, 48, 26), S(14), cv2.LINE_AA)
            cv2.ellipse(capa, (cx, cy), (self.r_tejas + S(7), self.r_tejas + S(7)), 0,
                        a0, a1, (95, 80, 40), 1, cv2.LINE_AA)

        # Anillo de marcas
        for g in range(0, 360, 3):
            largo = S(12) if g % 30 == 0 else S(5)
            ca, sa = math.cos(math.radians(g)), math.sin(math.radians(g))
            p0 = (int(cx + ca * self.r_ticks), int(cy + sa * self.r_ticks))
            p1 = (int(cx + ca * (self.r_ticks - largo)), int(cy + sa * (self.r_ticks - largo)))
            cv2.line(capa, p0, p1, CIAN if g % 30 == 0 else CIAN_OSC, 1, cv2.LINE_AA)
        cv2.circle(capa, (cx, cy), self.r_giro - S(12), CIAN_TENUE, 1, cv2.LINE_AA)

        # ---------------- Encabezado ----------------
        y_h = S(52)
        cv2.line(capa, (S(24), y_h), (cx - S(230), y_h), CIAN_OSC, 1, cv2.LINE_AA)
        cv2.line(capa, (cx - S(230), y_h), (cx - S(200), y_h - S(14)), CIAN_OSC, 1, cv2.LINE_AA)
        cv2.line(capa, (cx - S(200), y_h - S(14)), (cx + S(200), y_h - S(14)), CIAN_OSC, 1, cv2.LINE_AA)
        cv2.line(capa, (cx + S(200), y_h - S(14)), (cx + S(230), y_h), CIAN_OSC, 1, cv2.LINE_AA)
        cv2.line(capa, (cx + S(230), y_h), (W - S(24), y_h), CIAN_OSC, 1, cv2.LINE_AA)

        # ---------------- Panel izquierdo ----------------
        xi = S(24)
        cv2.line(capa, (xi, S(70)), (xi, S(650)), CIAN_OSC, 1, cv2.LINE_AA)
        cv2.line(capa, (xi, S(70)), (xi + S(14), S(70)), CIAN, max(1, S(2)))
        cv2.line(capa, (xi, S(650)), (xi + S(14), S(650)), CIAN, max(1, S(2)))
        # rieles de las barras
        for xb in self._x_barras_izq():
            self._marco_barra(capa, xb)
        # medidores circulares
        for (gx, gy) in self._pos_medidores_izq():
            self._marco_medidor(capa, gx, gy, S(46))
        # filas de eventos
        for i, _ in enumerate(self._FILAS_EVENTOS):
            yf = S(516) + i * S(34)
            cv2.circle(capa, (S(48), yf), S(7), CIAN_OSC, 1, cv2.LINE_AA)
            cv2.line(capa, (S(58), yf), (S(78), yf), CIAN_OSC, 1)
            cv2.line(capa, (S(78), yf), (S(250), yf), CIAN_TENUE, 1)

        # ---------------- Panel derecho ----------------
        xd = W - S(24)
        cv2.line(capa, (xd, S(70)), (xd, S(650)), CIAN_OSC, 1, cv2.LINE_AA)
        cv2.line(capa, (xd, S(70)), (xd - S(14), S(70)), CIAN, max(1, S(2)))
        cv2.line(capa, (xd, S(650)), (xd - S(14), S(650)), CIAN, max(1, S(2)))
        for xb in self._x_barras_der():
            self._marco_barra(capa, xb, bidireccional=True)
        hx, hy = self._pos_horizonte()
        self._marco_medidor(capa, hx, hy, S(56))
        gx, gy = self._pos_cabeceo()
        self._marco_medidor(capa, gx, gy, S(46))
        for i in range(4):
            yf = S(516) + i * S(34)
            cv2.circle(capa, (xd - S(24), yf), S(4), CIAN_OSC, -1, cv2.LINE_AA)
            cv2.line(capa, (xd - S(34), yf), (W - S(310), yf), CIAN_TENUE, 1)

        # ---------------- Pie ----------------
        y_p = S(668)
        cv2.line(capa, (S(24), y_p), (W - S(24), y_p), CIAN_TENUE, 1)

        # Brillo: desenfoque a un cuarto de resolucion, una sola vez
        chico = cv2.resize(capa, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        chico = cv2.GaussianBlur(chico, (0, 0), max(1.0, 3.0 * self.s))
        brillo = cv2.resize(chico, (W, H), interpolation=cv2.INTER_LINEAR)
        fondo = cv2.add(fondo, capa)
        fondo = cv2.addWeighted(fondo, 1.0, brillo, 0.9, 0)

        # ---------------- Rotulos estaticos ----------------
        T = self._txt
        T.poner(fondo, "NEURODRIVE", S(28), S(14), S(22), CIAN, negrita=True)
        T.poner(fondo, "VISION  //  MONITOR DE SOMNOLENCIA", S(200), S(20), S(13), GRIS)
        T.poner(fondo, "OJOS", S(40), S(76), S(15), CIAN, negrita=True)
        T.poner(fondo, "EAR", S(40) + T.medir("OJOS ", S(15), True)[0], S(79), S(12), GRIS)
        nombres = ("IZQ", "DER", "BOCA")
        for xb, n in zip(self._x_barras_izq(), nombres):
            T.poner(fondo, n, xb + self._S(14), S(436), S(11), GRIS, ancla="mt")
        (g1x, g1y), (g2x, g2y) = self._pos_medidores_izq()
        T.poner(fondo, "PERCLOS", g1x, g1y + S(56), S(11), GRIS, ancla="mt")
        T.poner(fondo, "PARPADEOS/MIN", g2x, g2y + S(56), S(11), GRIS, ancla="mt")
        T.poner(fondo, "EVENTOS", S(40), S(484), S(13), CIAN, negrita=True)
        for i, (_, etiqueta) in enumerate(self._FILAS_EVENTOS):
            T.poner(fondo, etiqueta, S(84), S(516) + i * S(34), S(12), GRIS, ancla="lb")

        T.poner(fondo, "POSTURA", W - S(40), S(76), S(15), CIAN, negrita=True, ancla="rt")
        T.poner(fondo, "CERO = NEUTRO", W - S(40) - T.medir("POSTURA  ", S(15), True)[0],
                S(79), S(11), GRIS, ancla="rt")
        for xb, n in zip(self._x_barras_der(), ("PITCH", "YAW", "ROLL")):
            T.poner(fondo, n, xb + S(14), S(436), S(11), GRIS, ancla="mt")
        # extremos de las barras de cabeza
        xb_p = self._x_barras_der()[0] + S(14)
        # (las fuentes Hershey no tienen triangulos: se usan letras)
        arr, abj = ("▲", "▼") if T.usa_truetype else ("A", "V")
        T.poner(fondo, arr, xb_p, S(103), S(10), GRIS, ancla="mb")
        T.poner(fondo, abj, xb_p, S(421), S(10), GRIS, ancla="mt")
        for xb in self._x_barras_der()[1:]:
            T.poner(fondo, "+", xb + S(14), S(103), S(11), GRIS, ancla="mb")
            T.poner(fondo, "-", xb + S(14), S(421), S(11), GRIS, ancla="mt")
        T.poner(fondo, "HORIZONTE", hx, hy + S(66), S(11), GRIS, ancla="mt")
        T.poner(fondo, "CABECEO", gx, gy + S(56), S(11), GRIS, ancla="mt")
        T.poner(fondo, "TELEMETRIA", W - S(40), S(484), S(13), CIAN, negrita=True, ancla="rt")

        T.poner(fondo, "MALLA 468 PTS", self.cx, self.cy + self.r_ext + S(14), S(10),
                CIAN_OSC, ancla="mt")
        T.poner(fondo, "q salir   m ocultar HUD   f pantalla completa", W - S(28), S(700),
                S(10), (110, 100, 90), ancla="rm")
        return fondo

    # Posiciones de los elementos (en un solo lugar para fondo y frame)

    _FILAS_EVENTOS = (
        ("parpadeo", "PARPADEO"),
        ("microsueno", "PARPADEO LARGO"),
        ("bostezo", "BOSTEZO"),
        ("frote", "FROTE DE OJOS"),
    )

    def _x_barras_izq(self) -> Tuple[int, int, int]:
        S = self._S
        return S(44), S(88), S(150)

    def _x_barras_der(self) -> Tuple[int, int, int]:
        x0 = self.ancho - self._S(1280 - 1066)
        return x0, x0 + self._S(52), x0 + self._S(104)

    def _pos_medidores_izq(self):
        S = self._S
        return (S(268), S(170)), (S(268), S(318))

    def _pos_horizonte(self):
        return self.ancho - self._S(1280 - 976), self._S(176)

    def _pos_cabeceo(self):
        return self.ancho - self._S(1280 - 976), self._S(330)

    def _geom_barra(self):
        S = self._S
        return S(112), S(412), S(28)   # y_arriba, y_abajo, ancho

    def _marco_barra(self, img, x, bidireccional=False) -> None:
        S = self._S
        y0, y1, w = self._geom_barra()
        cv2.rectangle(img, (x - S(4), y0 - S(4)), (x + w + S(4), y1 + S(4)), CIAN_TENUE, 1)
        # escuadras
        for (px, py, dx, dy) in ((x - S(4), y0 - S(4), 1, 1), (x + w + S(4), y0 - S(4), -1, 1),
                                 (x - S(4), y1 + S(4), 1, -1), (x + w + S(4), y1 + S(4), -1, -1)):
            cv2.line(img, (px, py), (px + dx * S(8), py), CIAN, 1)
            cv2.line(img, (px, py), (px, py + dy * S(8)), CIAN, 1)
        if bidireccional:
            ym = (y0 + y1) // 2
            cv2.line(img, (x - S(10), ym), (x + w + S(10), ym), CIAN, 1)

    def _marco_medidor(self, img, x, y, r) -> None:
        S = self._S
        cv2.circle(img, (x, y), r + S(8), CIAN_TENUE, 1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y), (r + S(8), r + S(8)), 0, 200, 250, CIAN, max(1, S(2)), cv2.LINE_AA)
        cv2.circle(img, (x, y), r, (60, 48, 26), max(2, S(9)), cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Elementos dinamicos
    # ------------------------------------------------------------------

    def _barra(self, img, x, nivel, color, marcas=(), pico=None) -> None:
        """Barra vertical que se llena desde abajo. nivel en [0, 1]."""
        y0, y1, w = self._geom_barra()
        n = self.SEGMENTOS
        alto_seg = (y1 - y0) / n
        encendidos = int(round(_recortar(nivel, 0.0, 1.0) * n))
        hueco = max(1, self._S(3))
        for i in range(n):
            ya = int(y1 - (i + 1) * alto_seg) + hueco
            yb = int(y1 - i * alto_seg)
            col = color if i < encendidos else APAGADO
            cv2.rectangle(img, (x, ya), (x + w, yb), col, -1)
        if encendidos:
            # tapa brillante en el ultimo segmento encendido
            ya = int(y1 - encendidos * alto_seg) + hueco
            cv2.rectangle(img, (x, ya), (x + w, ya + max(1, self._S(2))), BLANCO, -1)
        for (m, col_m) in marcas:
            ym = int(y1 - _recortar(m, 0.0, 1.0) * (y1 - y0))
            cv2.line(img, (x - self._S(9), ym), (x + w + self._S(9), ym), col_m, max(1, self._S(2)))
        if pico is not None and pico > 0.01:
            yp = int(y1 - _recortar(pico, 0.0, 1.0) * (y1 - y0))
            cv2.line(img, (x, yp), (x + w, yp), BLANCO, 1)

    def _barra_bidir(self, img, x, nivel, color, marca=None, picos=None) -> None:
        """
        Barra con el cero en el medio. nivel en [-1, 1]: positivo llena hacia
        ARRIBA, negativo hacia ABAJO.
        """
        y0, y1, w = self._geom_barra()
        ym = (y0 + y1) / 2
        n = self.SEGMENTOS // 2
        alto_seg = (ym - y0) / n
        nivel = _recortar(nivel, -1.0, 1.0)
        encendidos = int(round(abs(nivel) * n))
        hueco = max(1, self._S(3))
        for i in range(n):
            # mitad superior
            ya, yb = int(ym - (i + 1) * alto_seg) + hueco, int(ym - i * alto_seg) - 1
            col = color if (nivel > 0 and i < encendidos) else APAGADO
            cv2.rectangle(img, (x, ya), (x + w, yb), col, -1)
            # mitad inferior
            ya, yb = int(ym + i * alto_seg) + 1, int(ym + (i + 1) * alto_seg) - hueco
            col = color if (nivel < 0 and i < encendidos) else APAGADO
            cv2.rectangle(img, (x, ya), (x + w, yb), col, -1)
        if marca is not None:
            for signo in (1, -1):
                yy = int(ym - signo * _recortar(marca, 0.0, 1.0) * (ym - y0))
                cv2.line(img, (x - self._S(9), yy), (x + w + self._S(9), yy), ROJO, max(1, self._S(2)))
        if picos is not None:
            for signo, p in zip((1, -1), picos):
                if p > 0.02:
                    yy = int(ym - signo * _recortar(p, 0.0, 1.0) * (ym - y0))
                    cv2.line(img, (x, yy), (x + w, yy), BLANCO, 1)

    def _medidor(self, img, x, y, r, frac, color, texto, sub="") -> None:
        """Anillo que se completa en sentido horario desde arriba."""
        frac = _recortar(frac, 0.0, 1.0)
        if frac > 0.003:
            cv2.ellipse(img, (x, y), (r, r), -90, 0, 360 * frac, color,
                        max(2, self._S(9)), cv2.LINE_AA)
        self._txt.poner(img, texto, x, y - (self._S(5) if sub else 0), self._S(20),
                        BLANCO, negrita=True, ancla="mm")
        if sub:
            self._txt.poner(img, sub, x, y + self._S(16), self._S(10), GRIS, ancla="mm")

    def _color_nivel(self, frac_umbral: float):
        """Color segun que tan cerca del umbral esta (|desvio| / umbral)."""
        if frac_umbral >= 1.0:
            return ROJO
        if frac_umbral >= 0.65:
            return AMBAR
        return CIAN

    # ------------------------------------------------------------------
    # Mascara central
    # ------------------------------------------------------------------

    def _dibujar_mascara(self, img, puntos, datos_ojos, datos_boca, manos, dt) -> None:
        S = self._S
        pts = np.asarray(puntos, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < malla.NUM_PUNTOS or not np.all(np.isfinite(pts)):
            return
        pts = pts[:malla.NUM_PUNTOS]
        borde = pts[self._contorno]
        mn, mx = borde.min(axis=0), borde.max(axis=0)
        tam = float(max(mx[0] - mn[0], mx[1] - mn[1]))
        if tam < 4.0:
            return
        centro = (mn + mx) / 2.0
        escala_obj = (2.0 * self.r_mascara * 0.92) / tam
        if self._escala_mascara is None or dt <= 0:
            self._escala_mascara = escala_obj
        else:
            a = 1.0 - math.exp(-dt / self.TAU_ESCALA)
            self._escala_mascara += (escala_obj - self._escala_mascara) * a
        esc = self._escala_mascara
        dest = np.array((self.cx, self.cy), dtype=np.float32)

        def transformar(p):
            return ((np.asarray(p, np.float32) - centro) * esc + dest)

        q = transformar(pts)
        qi = np.round(q).astype(np.int32)

        # Malla de lineas (tenue)
        segs = qi[self._aristas]                     # (E, 2, 2)
        cv2.polylines(img, list(segs), False, CIAN_OSC, 1, cv2.LINE_AA)

        # Contornos con brillo (trazo grueso oscuro + fino claro)
        def contorno(idx, color, cerrado=False):
            poly = qi[np.asarray(idx, dtype=np.int32)]
            cv2.polylines(img, [poly], cerrado, CIAN_TENUE, max(2, S(4)), cv2.LINE_AA)
            cv2.polylines(img, [poly], cerrado, color, 1, cv2.LINE_AA)

        contorno(malla.CONTORNO_ROSTRO, CIAN, cerrado=True)
        for c in malla.CEJAS:
            contorno(c, CIAN)
        ojos_cerrados = bool(getattr(datos_ojos, "valido", False) and
                             getattr(datos_ojos, "ojos_cerrados", False))
        col_ojo = ROJO if ojos_cerrados else BLANCO
        for c in malla.OJO_IMG_IZQ + malla.OJO_IMG_DER:
            contorno(c, col_ojo)
        boca_abierta = bool(getattr(datos_boca, "valido", False) and
                            getattr(datos_boca, "boca_abierta", False))
        col_boca = AMBAR if boca_abierta else CIAN
        for c in malla.LABIOS_EXTERIOR + malla.LABIOS_INTERIOR:
            contorno(c, col_boca)

        # Puntos (vectorizado: un pixel brillante por landmark)
        H, W = img.shape[:2]
        dentro = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < H)
        qd = qi[dentro]
        img[qd[:, 1], qd[:, 0]] = (255, 240, 170)

        # Los 6 puntos del EAR de cada ojo (como en el logo)
        for (px, py) in qi[self._indices_ear]:
            cv2.circle(img, (int(px), int(py)), max(2, S(3)), col_ojo, -1, cv2.LINE_AA)

        # Escuadras de seguimiento alrededor de la cara
        bmn = np.round(transformar(mn)).astype(int) - S(14)
        bmx = np.round(transformar(mx)).astype(int) + S(14)
        L = S(22)
        for (px, py, dx, dy) in ((bmn[0], bmn[1], 1, 1), (bmx[0], bmn[1], -1, 1),
                                 (bmn[0], bmx[1], 1, -1), (bmx[0], bmx[1], -1, -1)):
            cv2.line(img, (int(px), int(py)), (int(px + dx * L), int(py)), CIAN, max(1, S(2)))
            cv2.line(img, (int(px), int(py)), (int(px), int(py + dy * L)), CIAN, max(1, S(2)))

        # Manos con la misma transformacion
        for mano in manos or ():
            try:
                arr = np.asarray(mano, dtype=np.float32).reshape(-1, 2)
            except (ValueError, TypeError):
                continue
            if arr.shape[0] < 21 or not np.all(np.isfinite(arr)):
                continue
            mi = np.round(transformar(arr[:21])).astype(np.int32)
            for (i, j) in _CONEXIONES_MANO:
                cv2.line(img, tuple(int(v) for v in mi[i]), tuple(int(v) for v in mi[j]),
                         VIOLETA, max(1, S(2)), cv2.LINE_AA)
            for p in mi:
                cv2.circle(img, (int(p[0]), int(p[1])), max(2, S(4)), VIOLETA, -1, cv2.LINE_AA)

    def _dibujar_busqueda(self, img, t) -> None:
        """Barrido de radar cuando no hay rostro."""
        S = self._S
        ang = (t * 120.0) % 360.0
        for k in range(14):
            a = math.radians(ang - k * 3.0)
            inten = 1.0 - k / 14.0
            col = tuple(int(c * inten) for c in CIAN)
            p1 = (int(self.cx + math.cos(a) * (self.r_giro - S(16))),
                  int(self.cy + math.sin(a) * (self.r_giro - S(16))))
            cv2.line(img, (self.cx, self.cy), p1, col, 1, cv2.LINE_AA)
        parpadeo = (int(t * 2) % 2) == 0
        self._txt.poner(img, "BUSCANDO ROSTRO", self.cx, self.cy + S(40), S(18),
                        AMBAR if parpadeo else GRIS, negrita=True, ancla="mm")

    # ------------------------------------------------------------------
    # Eventos
    # ------------------------------------------------------------------

    def _registrar(self, ts, texto, color, luz=None, alerta=False) -> None:
        self._eventos.appendleft(_Evento(ts, texto, color))
        if luz:
            self._luces[luz] = ts
        if alerta:
            self._ts_alerta = ts
            self._color_alerta = color

    def _procesar_eventos(self, ts, datos_rostro, datos_ojos, datos_boca,
                          datos_frote, cabeceo_en_curso) -> None:
        rostro = bool(getattr(datos_rostro, "rostro_presente", False))
        if rostro:
            self._ts_sin_rostro = None
            self._aviso_rostro_perdido = False
        else:
            if self._ts_sin_rostro is None:
                self._ts_sin_rostro = ts
            elif ts - self._ts_sin_rostro > 2.0 and not self._aviso_rostro_perdido:
                self._registrar(ts, "ROSTRO PERDIDO", AMBAR)
                self._aviso_rostro_perdido = True

        if datos_ojos is not None and getattr(datos_ojos, "valido", False):
            ev = getattr(datos_ojos, "evento_parpadeo", "") or ""
            dur = _finito(getattr(datos_ojos, "duracion_parpadeo_ms", 0.0))
            if ev == "normal":
                self._luces["parpadeo"] = ts
            elif ev == "lento":
                self._registrar(ts, f"PARPADEO LENTO {dur:.0f} ms", AMBAR, "microsueno")
            elif ev:
                self._registrar(ts, f"MICROSUEÑO {dur:.0f} ms", ROJO, "microsueno", alerta=True)

        if datos_boca is not None and getattr(datos_boca, "evento_bostezo", False):
            dur = _finito(getattr(datos_boca, "duracion_bostezo_ms", 0.0)) / 1000.0
            self._registrar(ts, f"BOSTEZO {dur:.1f} s", AMBAR, "bostezo", alerta=True)

        if datos_frote is not None and getattr(datos_frote, "evento_frote_iniciado", False):
            self._registrar(ts, "FROTE DE OJOS", AMBAR, "frote", alerta=True)
        if datos_frote is not None and getattr(datos_frote, "frote_en_curso", False):
            self._luces["frote"] = ts

        if cabeceo_en_curso and not self._cabeceo_prev:
            self._registrar(ts, "CABECEO", ROJO, alerta=True)
        self._cabeceo_prev = bool(cabeceo_en_curso)

    # ------------------------------------------------------------------
    # API publica
    # ------------------------------------------------------------------

    def render(
        self,
        datos_rostro=None,
        datos_cabeza=None,
        datos_ojos=None,
        datos_boca=None,
        datos_frote=None,
        *,
        fps: float = 0.0,
        cabeceo_en_curso: bool = False,
        cabeceos_contados: int = 0,
        progreso_cabeceo: float = 0.0,
        stats_mq: Optional[dict] = None,
        ts: Optional[float] = None,
    ) -> np.ndarray:
        """
        Dibuja un frame del HUD. Cualquier dato puede venir en None o
        invalido: el HUD lo muestra apagado, nunca lanza excepcion.

        Args:
            ts: tiempo en segundos (time.monotonic()). Se puede pasar para
                tests reproducibles; por defecto usa el reloj.
        """
        ts = time.monotonic() if ts is None else float(ts)
        try:
            self._render(ts, datos_rostro, datos_cabeza, datos_ojos, datos_boca,
                         datos_frote, fps, cabeceo_en_curso, cabeceos_contados,
                         progreso_cabeceo, stats_mq or {})
        except Exception as e:  # un error de dibujo no debe tirar la vision
            self._fallos_render += 1
            if self._fallos_render <= 3:
                _log.exception("HUD: error dibujando el frame: %s", e)
            np.copyto(self._lienzo, self._fondo)
            self._txt.poner(self._lienzo, "HUD: error de dibujo (ver log)",
                            self.cx, self.cy, self._S(16), ROJO, ancla="mm")
        return self._lienzo

    @property
    def fallos_render(self) -> int:
        return self._fallos_render

    @property
    def eventos(self) -> list:
        """Textos de los ultimos eventos (el mas nuevo primero)."""
        return [e.texto for e in self._eventos]

    def _render(self, ts, datos_rostro, datos_cabeza, datos_ojos, datos_boca,
                datos_frote, fps, cabeceo_en_curso, cabeceos_contados,
                progreso_cabeceo, stats_mq) -> None:
        S, T, W = self._S, self._txt, self.ancho
        dt = 0.0 if self._ts_prev is None else _recortar(ts - self._ts_prev, 0.0, 0.5)
        self._ts_prev = ts

        img = self._lienzo
        np.copyto(img, self._fondo)

        self._procesar_eventos(ts, datos_rostro, datos_ojos, datos_boca,
                               datos_frote, cabeceo_en_curso)
        rostro = bool(getattr(datos_rostro, "rostro_presente", False))

        # ---------------- Encabezado dinamico ----------------
        fps = _finito(fps)
        col_fps = CIAN if fps >= 10 else AMBAR if fps >= 7 else ROJO
        T.poner(img, time.strftime("%H:%M:%S"), self.cx, S(28), S(20), CIAN,
                negrita=True, ancla="mm")
        T.poner(img, f"FPS {fps:4.1f}", W - S(28), S(20), S(14), col_fps,
                negrita=True, ancla="rt")
        chip = "ROSTRO OK" if rostro else "SIN ROSTRO"
        col_chip = CIAN if rostro else AMBAR
        T.poner(img, chip, W - S(140), S(20), S(14), col_chip, negrita=True, ancla="rt")

        # ---------------- Anillo giratorio ----------------
        self._angulo_giro = (self._angulo_giro + dt * 25.0) % 360.0
        col_giro = self._color_alerta if ts - self._ts_alerta < self.DURACION_ALERTA else CIAN
        for i in range(0, 360, 10):
            a0 = self._angulo_giro + i
            cv2.ellipse(img, (self.cx, self.cy), (self.r_giro, self.r_giro), 0,
                        a0, a0 + 5, col_giro, max(2, S(7)), cv2.LINE_AA)
        cv2.ellipse(img, (self.cx, self.cy), (self.r_giro + S(6), self.r_giro + S(6)), 0,
                    -self._angulo_giro * 2, -self._angulo_giro * 2 + 60, BLANCO, 1, cv2.LINE_AA)

        # ---------------- Mascara ----------------
        puntos = getattr(datos_rostro, "puntos_pixeles", None) if rostro else None
        manos = getattr(datos_frote, "landmarks_manos", None) if datos_frote is not None else None
        if puntos is not None:
            self._dibujar_mascara(img, puntos, datos_ojos, datos_boca, manos, dt)
        else:
            self._escala_mascara = None
            self._dibujar_busqueda(img, ts)

        # ---------------- Panel izquierdo: ojos y boca ----------------
        ojos_ok = rostro and datos_ojos is not None and getattr(datos_ojos, "valido", False)
        boca_ok = rostro and datos_boca is not None and getattr(datos_boca, "valido", False)
        ear_i = _finito(getattr(datos_ojos, "ear_izq", 0.0)) if ojos_ok else 0.0
        ear_d = _finito(getattr(datos_ojos, "ear_der", 0.0)) if ojos_ok else 0.0
        mar = _finito(getattr(datos_boca, "mar", 0.0)) if boca_ok else 0.0
        ear_i = self._suavizar("ear_i", ear_i, dt, self.TAU_VALORES)
        ear_d = self._suavizar("ear_d", ear_d, dt, self.TAU_VALORES)
        mar = self._suavizar("mar", mar, dt, self.TAU_VALORES)

        m_cierre = self.umbral_ear_cierre / self.ear_max
        m_apert = self.umbral_ear_apertura / self.ear_max
        marcas_ear = ((m_apert, AMBAR), (m_cierre, ROJO))

        def col_ear(e):
            if not ojos_ok:
                return CIAN_OSC
            if e < self.umbral_ear_cierre:
                return ROJO
            if e < self.umbral_ear_apertura:
                return AMBAR
            return CIAN

        xb1, xb2, xb3 = self._x_barras_izq()
        self._barra(img, xb1, ear_i / self.ear_max, col_ear(ear_i), marcas_ear)
        self._barra(img, xb2, ear_d / self.ear_max, col_ear(ear_d), marcas_ear)
        col_mar = (CIAN_OSC if not boca_ok else
                   ROJO if mar >= self.umbral_mar else
                   AMBAR if mar >= self.umbral_mar * 0.75 else CIAN)
        nivel_mar = mar / self.mar_max
        self._barra(img, xb3, nivel_mar, col_mar, ((self.umbral_mar / self.mar_max, ROJO),),
                    pico=self._pico("mar", nivel_mar, dt))
        for xb, v, ok in ((xb1, ear_i, ojos_ok), (xb2, ear_d, ojos_ok), (xb3, mar, boca_ok)):
            T.poner(img, f"{v:.2f}" if ok else "--", xb + S(14), S(454), S(13),
                    BLANCO if ok else GRIS, negrita=True, ancla="mt")

        (g1x, g1y), (g2x, g2y) = self._pos_medidores_izq()
        perclos = _finito(getattr(datos_ojos, "perclos", 0.0)) if ojos_ok else 0.0
        perclos = self._suavizar("perclos", perclos, dt, 0.3)
        col_p = ROJO if perclos >= 0.15 else AMBAR if perclos >= 0.08 else CIAN
        self._medidor(img, g1x, g1y, S(46), perclos / 0.3, col_p,
                      f"{perclos * 100:.0f}%" if ojos_ok else "--")
        bpm = _finito(getattr(datos_ojos, "parpadeos_por_minuto", 0.0)) if ojos_ok else 0.0
        bpm = self._suavizar("bpm", bpm, dt, 0.3)
        self._medidor(img, g2x, g2y, S(46), bpm / 30.0, CIAN,
                      f"{bpm:.0f}" if ojos_ok else "--", "por min")

        # luces de eventos
        for i, (clave, _) in enumerate(self._FILAS_EVENTOS):
            yf = S(516) + i * S(34)
            t_luz = self._luces.get(clave, -1e9)
            activa = ts - t_luz < self.DURACION_LUZ
            if activa:
                col = CIAN if clave == "parpadeo" else ROJO if clave == "microsueno" else AMBAR
                cv2.circle(img, (S(48), yf), S(5), col, -1, cv2.LINE_AA)
                cv2.line(img, (S(78), yf), (S(250), yf), col, 1)
        manos_n = int(_finito(getattr(datos_frote, "manos_detectadas", 0))) if datos_frote is not None else 0
        T.poner(img, f"MANOS {manos_n}", S(250), S(516) + 3 * S(34), S(11),
                VIOLETA if manos_n else GRIS, ancla="rb")

        # ---------------- Panel derecho: postura ----------------
        cab_ok = rostro and datos_cabeza is not None and getattr(datos_cabeza, "valido", False)
        crudos = ((_finito(getattr(datos_cabeza, "pitch_deg", 0.0)),
                   _finito(getattr(datos_cabeza, "yaw_deg", 0.0)),
                   _finito(getattr(datos_cabeza, "roll_deg", 0.0))) if cab_ok else (None,) * 3)
        devs = []
        for k, (nombre, xb, crudo, neutro, umbral, rango) in enumerate(zip(
                ("pitch", "yaw", "roll"), self._x_barras_der(), crudos,
                self.neutros, self.umbrales_cabeza, self.rangos_cabeza)):
            dev = 0.0 if crudo is None else crudo - neutro
            dev = self._suavizar("dev_" + nombre, dev, dt, self.TAU_VALORES)
            devs.append(dev)
            # Pitch positivo = cabeza ABAJO -> la barra baja (nivel negativo)
            nivel = (-dev if nombre == "pitch" else dev) / rango
            col = CIAN_OSC if crudo is None else self._color_nivel(abs(dev) / umbral)
            p_arr = self._pico(nombre + "+", max(0.0, nivel), dt)
            p_abj = self._pico(nombre + "-", max(0.0, -nivel), dt)
            self._barra_bidir(img, xb, nivel, col, marca=umbral / rango, picos=(p_arr, p_abj))
            T.poner(img, f"{dev:+.0f}°" if crudo is not None else "--", xb + S(14), S(454),
                    S(13), BLANCO if crudo is not None else GRIS, negrita=True, ancla="mt")

        # horizonte artificial (roll gira la linea, pitch la desplaza)
        hx, hy = self._pos_horizonte()
        r = S(50)
        if cab_ok:
            pitch_d, _, roll_d = devs
            off = _recortar(pitch_d / self.rangos_cabeza[0], -1.0, 1.0) * r * 0.8
            a = math.radians(roll_d)
            dx, dy = math.cos(a) * r, math.sin(a) * r
            c = (hx, hy - off)
            col_h = self._color_nivel(max(abs(pitch_d) / self.umbrales_cabeza[0],
                                          abs(roll_d) / self.umbrales_cabeza[2]))
            p1 = (int(c[0] - dx), int(c[1] - dy))
            p2 = (int(c[0] + dx), int(c[1] + dy))
            cv2.line(img, p1, p2, col_h, max(2, S(3)), cv2.LINE_AA)
            cv2.circle(img, (int(c[0]), int(c[1])), S(4), col_h, -1, cv2.LINE_AA)
        cv2.line(img, (hx - S(18), hy), (hx - S(6), hy), BLANCO, 1)
        cv2.line(img, (hx + S(6), hy), (hx + S(18), hy), BLANCO, 1)
        cv2.line(img, (hx, hy - S(6)), (hx, hy + S(6)), BLANCO, 1)

        gx, gy = self._pos_cabeceo()
        prog = _recortar(_finito(progreso_cabeceo), 0.0, 1.0) if cab_ok else 0.0
        col_c = ROJO if cabeceo_en_curso else AMBAR if prog > 0 else CIAN
        self._medidor(img, gx, gy, S(46), 1.0 if cabeceo_en_curso else prog, col_c,
                      str(int(_finito(cabeceos_contados))), "contados")

        # telemetria
        xd = W - S(40)
        filas = (
            ("NEUTRO", f"{self.neutros[0]:+.0f} / {self.neutros[1]:+.0f} / {self.neutros[2]:+.0f}°"),
            ("UMBRAL CABECEO", f"{self.umbrales_cabeza[0]:.0f}°"),
            ("MQ ENVIADOS", str(int(_finito(stats_mq.get("mensajes_enviados", 0))))),
            ("PROC. ROSTRO", f"{_finito(getattr(datos_rostro, 'tiempo_procesamiento_ms', 0.0)):.0f} ms"),
        )
        for i, (et, val) in enumerate(filas):
            yf = S(516) + i * S(34)
            T.poner(img, et, W - S(310), yf - S(2), S(11), GRIS, ancla="lb")
            T.poner(img, val, xd - S(14), yf - S(2), S(12), BLANCO, ancla="rb")

        # ---------------- Pie: registro y estado ----------------
        x = S(28)
        if not self._eventos:
            T.poner(img, "SIN EVENTOS", x, S(690), S(12), GRIS, ancla="lm")
        for i, ev in enumerate(list(self._eventos)[:3]):
            hace = ts - ev.ts
            col = ev.color if hace < 10 else GRIS
            txt = f"{ev.texto}  ({hace:.0f} s)"
            T.poner(img, txt, x, S(690), S(12), col, negrita=(i == 0), ancla="lm")
            x += T.medir(txt, S(12), i == 0)[0] + S(28)

        # ---------------- Alerta: destello en el borde ----------------
        hace = ts - self._ts_alerta
        if hace < self.DURACION_ALERTA and (int(hace * 4) % 2 == 0):
            g = max(2, S(4))
            H = self.alto
            col = self._color_alerta
            L = S(90)
            for (px, py, dx, dy) in ((0, 0, 1, 1), (W - 1, 0, -1, 1),
                                     (0, H - 1, 1, -1), (W - 1, H - 1, -1, -1)):
                cv2.line(img, (px, py), (px + dx * L, py), col, g)
                cv2.line(img, (px, py), (px, py + dy * L), col, g)
            if self._eventos:
                T.poner(img, self._eventos[0].texto, self.cx, S(72), S(18), col,
                        negrita=True, ancla="mm")


# Conexiones del esqueleto de la mano (21 landmarks de MediaPipe Hands)
_CONEXIONES_MANO = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
