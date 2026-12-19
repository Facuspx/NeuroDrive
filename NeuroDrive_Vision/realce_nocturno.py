"""
NeuroDrive Vision - Realce nocturno
===================================

Realce de contraste (CLAHE) que se aplica al cuadro antes de entregarlo a
MediaPipe FaceMesh, para recuperar el rostro en imagenes oscuras o de bajo
contraste (conduccion nocturna con iluminacion IR debil).

Como funciona:
    - Pasa el cuadro BGR a YCrCb y aplica CLAHE solo sobre la luminancia
      (Y). El color no se toca, asi que no aparecen tintes nuevos.
    - Devuelve el cuadro en RGB, que es lo que pide MediaPipe: se ahorra la
      conversion BGR -> RGB que el detector haria de todos modos.

Modos (config.yaml, vision.clahe_modo):
    - "apagado": no hace nada (comportamiento original).
    - "siempre": realza cada cuadro.
    - "auto":    realza solo si el brillo medio del cuadro baja de
                 clahe_umbral_brillo. Para no alternar cuadro a cuadro cuando
                 el brillo ronda el umbral, se apaga recien cuando supera el
                 umbral + HISTERESIS. Alternar cambiaria levemente la
                 posicion de los landmarks y meteria ruido en el EAR.

Costo: en un cuadro de 640x480 el CLAHE tarda unos pocos milisegundos en la
Pi 5. El brillo se mide sobre una submuestra de 1 de cada 8 pixeles por eje
(~4800 pixeles), que alcanza para un promedio y cuesta casi nada.

Solo cambia lo que analiza MediaPipe: el cuadro que se dibuja en pantalla es
el original.

API:
    realce = RealceNocturno(modo="auto", umbral_brillo=70)
    frame_rgb = realce.preparar_rgb(frame_bgr)   # siempre devuelve RGB
    realce.activo        # True si el ultimo cuadro se realzo
    realce.brillo_medio  # brillo medido en el ultimo cuadro (0-255)
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np


_log = logging.getLogger("NeuroDrive.RealceNocturno")


MODOS = ("apagado", "siempre", "auto")


class RealceNocturno:
    """Realce CLAHE opcional sobre la luminancia. No es thread-safe."""

    # Niveles de brillo (0-255) por encima del umbral que hay que superar
    # para apagar el realce en modo auto.
    HISTERESIS = 10.0

    # Paso de submuestreo para medir el brillo.
    PASO_BRILLO = 8

    def __init__(
        self,
        modo: str = "apagado",
        umbral_brillo: float = 70.0,
        limite: float = 2.0,
        grilla: int = 8,
    ) -> None:
        self.modo = str(modo).strip().lower()
        if self.modo not in MODOS:
            raise ValueError(f"modo '{modo}' invalido, opciones: {', '.join(MODOS)}")
        self.umbral_brillo = float(umbral_brillo)
        if not (0.0 < self.umbral_brillo < 255.0):
            raise ValueError(f"umbral_brillo fuera de (0,255): {umbral_brillo}")
        self.limite = float(limite)
        if not (0.0 < self.limite <= 40.0):
            raise ValueError(f"limite fuera de (0,40]: {limite}")
        self.grilla = int(grilla)
        if not (1 <= self.grilla <= 32):
            raise ValueError(f"grilla fuera de [1,32]: {grilla}")

        self._clahe = cv2.createCLAHE(
            clipLimit=self.limite, tileGridSize=(self.grilla, self.grilla)
        )
        # Estado de la histeresis en modo auto
        self._encendido = False
        self.activo = False
        self.brillo_medio: Optional[float] = None
        self.cuadros_realzados = 0

    @classmethod
    def desde_config(cls, config) -> "RealceNocturno":
        """Construye el realce con los valores de config.vision."""
        v = config.vision
        return cls(
            modo=v.clahe_modo,
            umbral_brillo=v.clahe_umbral_brillo,
            limite=v.clahe_limite,
            grilla=v.clahe_grilla,
        )

    # ------------------------------------------------------------------

    @classmethod
    def medir_brillo(cls, frame_bgr: np.ndarray) -> float:
        """Brillo medio aproximado (0-255) de un cuadro BGR uint8."""
        sub = frame_bgr[:: cls.PASO_BRILLO, :: cls.PASO_BRILLO]
        if sub.size == 0:
            return 0.0
        # Luminancia BT.601 aproximada: 0.114 B + 0.587 G + 0.299 R
        b = float(sub[..., 0].mean())
        g = float(sub[..., 1].mean())
        r = float(sub[..., 2].mean())
        return 0.114 * b + 0.587 * g + 0.299 * r

    def _decidir(self, frame_bgr: np.ndarray) -> bool:
        if self.modo == "apagado":
            self.brillo_medio = None
            return False
        self.brillo_medio = self.medir_brillo(frame_bgr)
        if self.modo == "siempre":
            return True
        # auto con histeresis
        if self._encendido:
            if self.brillo_medio > self.umbral_brillo + self.HISTERESIS:
                self._encendido = False
                _log.info("Realce nocturno apagado (brillo %.0f)", self.brillo_medio)
        elif self.brillo_medio < self.umbral_brillo:
            self._encendido = True
            _log.info("Realce nocturno encendido (brillo %.0f)", self.brillo_medio)
        return self._encendido

    def realzar_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Aplica CLAHE sobre la luminancia y devuelve un cuadro BGR nuevo."""
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[..., 0] = self._clahe.apply(np.ascontiguousarray(ycrcb[..., 0]))
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def preparar_rgb(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Devuelve el cuadro en RGB para MediaPipe, realzado si corresponde.

        No modifica frame_bgr.
        """
        self.activo = self._decidir(frame_bgr)
        if not self.activo:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.cuadros_realzados += 1
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[..., 0] = self._clahe.apply(np.ascontiguousarray(ycrcb[..., 0]))
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    def reiniciar(self) -> None:
        """Vuelve el estado de la histeresis al inicial."""
        self._encendido = False
        self.activo = False
        self.brillo_medio = None

    def __repr__(self) -> str:
        return (
            f"RealceNocturno(modo={self.modo}, umbral={self.umbral_brillo:g}, "
            f"limite={self.limite:g}, grilla={self.grilla}, activo={self.activo})"
        )


__all__ = ["RealceNocturno", "MODOS"]
