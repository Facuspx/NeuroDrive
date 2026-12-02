"""
Neuro_voz - Reproductor (aplay cancelable)
==========================================

Reproduce un WAV por la placa WM8960 sin bloquear a quien lo llama, y lo
puede cortar en cualquier momento.

Arquitectura (misma costura que el buzzer):

    Reproductor  ->  BackendReproduccion (abstracto)
                       |-- BackendAplay              (real: subproceso aplay)
                       |-- BackendSimuladoReproduccion (tests: proceso falso)

Por que aplay como subproceso (y no una libreria de audio en Python):
  - Cortar = mandar SIGTERM a un proceso. Inmediato y sin estados raros
    dentro de nuestro proceso (un stream de PortAudio colgado puede trabar
    el hilo que lo maneja).
  - Si aplay falla o se cuelga, el Core no se entera mas que por el codigo
    de salida. Aislamiento de fallas a nivel de proceso del SO.
  - Sin dependencias nuevas: aplay viene con alsa-utils.

Decisiones:
  - ULTIMO GANA. reproducir() corta lo que este sonando y arranca lo nuevo.
    Un aviso de CRITICO reemplaza a uno de ALERTA_LEVE a mitad de frase.
  - CONTADOR DE GENERACION. Cada reproduccion tiene un numero. El hilo que
    vigila un aplay viejo compara su numero con el actual antes de
    reintentar o contar estadisticas: un proceso reemplazado nunca dispara
    un reintento que pise al nuevo. (Mismo patron que el buzzer.)
  - UN REINTENTO ante "Device or resource busy": pasa si PipeWire (sesion
    de escritorio por VNC) o un aplay anterior todavia no soltaron la
    placa. Se espera un momento y se reintenta una sola vez.
  - TERMINACION EN DOS PASOS: SIGTERM, espera corta, y SIGKILL si no murio.
    Nunca quedan procesos aplay huerfanos sosteniendo el dispositivo.
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

_log = logging.getLogger("NeuroDrive.Voz.Reproductor")

DISPOSITIVO_DEFAULT = "plughw:CARD=wm8960soundcard"

# Textos de error de ALSA que justifican un reintento.
_ERRORES_REINTENTABLES = ("busy", "ocupado", "resource temporarily unavailable")


# =============================================================================
#                        BACKENDS
# =============================================================================


class ProcesoAudio(ABC):
    """Handle de una reproduccion en curso."""

    @abstractmethod
    def esperar(self, timeout: Optional[float] = None) -> Optional[int]:
        """Espera el fin. Retorna el codigo de salida, o None si sigue."""

    @abstractmethod
    def terminar(self) -> None:
        """Corta la reproduccion (idempotente)."""

    @abstractmethod
    def mensaje_error(self) -> str:
        """Texto de error del proceso (vacio si no hubo)."""


class BackendReproduccion(ABC):
    @abstractmethod
    def lanzar(self, ruta: Path, dispositivo: str) -> ProcesoAudio:
        """Arranca la reproduccion y retorna sin esperar."""

    def dispositivo_presente(self, dispositivo: str) -> Optional[bool]:
        """True/False si se puede verificar; None si no se sabe."""
        return None


class _ProcesoAplay(ProcesoAudio):
    def __init__(self, popen: subprocess.Popen) -> None:
        self._p = popen
        self._stderr: Optional[str] = None
        self._lock = threading.Lock()

    def esperar(self, timeout: Optional[float] = None) -> Optional[int]:
        try:
            self._p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        return self._p.returncode

    def terminar(self) -> None:
        if self._p.poll() is not None:
            return
        try:
            self._p.terminate()                    # SIGTERM
            try:
                self._p.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self._p.kill()                     # SIGKILL
                self._p.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired) as e:
            _log.warning("No se pudo terminar aplay (pid %s): %s", self._p.pid, e)

    def mensaje_error(self) -> str:
        with self._lock:
            if self._stderr is None:
                if self._p.poll() is None or self._p.stderr is None:
                    return ""
                try:
                    self._stderr = self._p.stderr.read().strip()
                except (OSError, ValueError):
                    self._stderr = ""
            return self._stderr


class BackendAplay(BackendReproduccion):
    """Backend real: `aplay -q -D <dispositivo> <wav>`."""

    def lanzar(self, ruta: Path, dispositivo: str) -> ProcesoAudio:
        try:
            p = subprocess.Popen(
                ["aplay", "-q", "-D", dispositivo, str(ruta)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,   # aplay escribe poco: no se llena
                text=True,
                start_new_session=True,   # Ctrl+C del Core no le llega directo
            )
        except FileNotFoundError as e:
            raise RuntimeError("aplay no encontrado (sudo apt install alsa-utils)") from e
        return _ProcesoAplay(p)

    def dispositivo_presente(self, dispositivo: str) -> Optional[bool]:
        """Para 'plughw:CARD=X' / 'hw:CARD=X' busca X en /proc/asound/cards.

        Con otros nombres (p. ej. 'default') no se puede verificar: None.
        """
        if "CARD=" not in dispositivo:
            return None
        nombre = dispositivo.split("CARD=", 1)[1].split(",", 1)[0]
        try:
            with open("/proc/asound/cards", encoding="utf-8") as f:
                return f"[{nombre}" in f.read().replace(" ", "")
        except OSError:
            return None


class _ProcesoSimulado(ProcesoAudio):
    def __init__(self, duracion_s: float, codigo: int, error: str) -> None:
        self._fin = threading.Event()
        self._codigo = codigo
        self._error = error
        self.cortado = False
        self._timer = threading.Timer(duracion_s, self._fin.set)
        self._timer.daemon = True
        self._timer.start()

    def esperar(self, timeout: Optional[float] = None) -> Optional[int]:
        if not self._fin.wait(timeout):
            return None
        return -15 if self.cortado else self._codigo

    def terminar(self) -> None:
        if not self._fin.is_set():
            self.cortado = True
            self._timer.cancel()
            self._fin.set()

    def mensaje_error(self) -> str:
        return "" if self.cortado or self._codigo == 0 else self._error


class BackendSimuladoReproduccion(BackendReproduccion):
    """Backend de tests: cada 'reproduccion' dura `duracion_s`.

    fallos: lista de (codigo, mensaje) que se consumen en orden en cada
    lanzar(); cuando se agota, las reproducciones salen con codigo 0.
    """

    def __init__(self, duracion_s: float = 0.2,
                 fallos: Optional[List[tuple]] = None,
                 presente: Optional[bool] = True) -> None:
        self.duracion_s = duracion_s
        self.fallos = list(fallos or [])
        self.presente = presente
        self.lanzados: List[Path] = []
        self.procesos: List[_ProcesoSimulado] = []

    def lanzar(self, ruta: Path, dispositivo: str) -> ProcesoAudio:
        self.lanzados.append(Path(ruta))
        codigo, msg = self.fallos.pop(0) if self.fallos else (0, "")
        dur = self.duracion_s if codigo == 0 else 0.01
        p = _ProcesoSimulado(dur, codigo, msg)
        self.procesos.append(p)
        return p

    def dispositivo_presente(self, dispositivo: str) -> Optional[bool]:
        return self.presente


# =============================================================================
#                        REPRODUCTOR
# =============================================================================


@dataclass
class EstadisticasReproduccion:
    lanzadas: int = 0
    completas: int = 0
    cortadas: int = 0
    fallidas: int = 0
    reintentos: int = 0


class Reproductor:
    """Reproduccion no bloqueante y cancelable, una a la vez."""

    def __init__(self, dispositivo: str = DISPOSITIVO_DEFAULT,
                 backend: Optional[BackendReproduccion] = None,
                 espera_reintento_s: float = 0.3) -> None:
        self.dispositivo = dispositivo
        self.backend = backend or BackendAplay()
        self.espera_reintento_s = espera_reintento_s
        self.stats = EstadisticasReproduccion()
        self._lock = threading.Lock()
        self._generacion = 0
        self._actual: Optional[ProcesoAudio] = None
        self._cerrado = False

    def dispositivo_presente(self) -> Optional[bool]:
        return self.backend.dispositivo_presente(self.dispositivo)

    def reproducir(self, ruta: Path) -> int:
        """Corta lo que suene y reproduce `ruta`. Retorna el n° de generacion.

        No bloquea: un hilo vigia espera el fin del proceso.
        """
        with self._lock:
            if self._cerrado:
                raise RuntimeError("Reproductor cerrado")
            self._generacion += 1
            gen = self._generacion
            anterior, self._actual = self._actual, None
        if anterior is not None:
            anterior.terminar()          # fuera del lock: puede tardar 0.5 s
        self._lanzar(Path(ruta), gen, reintento=False)
        return gen

    def detener_actual(self) -> None:
        """Corta la reproduccion en curso (si hay). Idempotente."""
        with self._lock:
            self._generacion += 1        # invalida vigias y reintentos
            anterior, self._actual = self._actual, None
        if anterior is not None:
            anterior.terminar()

    def ocupado(self) -> bool:
        with self._lock:
            return self._actual is not None

    def esperar_fin(self, timeout: float = 10.0) -> bool:
        """Bloquea hasta que no haya nada sonando (para tests y test_voz)."""
        limite = time.monotonic() + timeout
        while time.monotonic() < limite:
            if not self.ocupado():
                return True
            time.sleep(0.02)
        return False

    def cerrar(self) -> None:
        with self._lock:
            self._cerrado = True
        self.detener_actual()

    # ------------------------------------------------------------ interno

    def _lanzar(self, ruta: Path, gen: int, reintento: bool) -> None:
        try:
            proc = self.backend.lanzar(ruta, self.dispositivo)
        except Exception as e:
            _log.error("No se pudo lanzar la reproduccion de %s: %s", ruta.name, e)
            with self._lock:
                self.stats.fallidas += 1
            return
        with self._lock:
            if gen != self._generacion:
                # Nos reemplazaron mientras lanzabamos: cortar ya.
                cortar = True
            else:
                cortar = False
                self._actual = proc
                self.stats.lanzadas += 1
                if reintento:
                    self.stats.reintentos += 1
        if cortar:
            proc.terminar()
            return
        threading.Thread(target=self._vigilar, args=(proc, ruta, gen, reintento),
                         name=f"VozVigia-{gen}", daemon=True).start()

    def _vigilar(self, proc: ProcesoAudio, ruta: Path, gen: int,
                 reintento: bool) -> None:
        codigo = proc.esperar()
        error = proc.mensaje_error()
        with self._lock:
            vigente = gen == self._generacion
            if self._actual is proc:
                self._actual = None
            if not vigente:
                self.stats.cortadas += 1
                return
            if codigo == 0:
                self.stats.completas += 1
                return
            reintentable = (not reintento) and any(
                k in error.lower() for k in _ERRORES_REINTENTABLES)
            if not reintentable:
                self.stats.fallidas += 1
        if not reintentable:
            _log.error("aplay termino con codigo %s reproduciendo %s: %s",
                       codigo, ruta.name, error or "(sin mensaje)")
            return
        _log.warning("Dispositivo ocupado, reintento en %.1f s: %s",
                     self.espera_reintento_s, error)
        time.sleep(self.espera_reintento_s)
        with self._lock:
            if gen != self._generacion or self._cerrado:
                self.stats.cortadas += 1
                return
        self._lanzar(ruta, gen, reintento=True)
