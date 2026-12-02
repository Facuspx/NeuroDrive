"""
Neuro_voz - Sintetizador (Piper TTS con cache de WAV)
=====================================================

Convierte texto en un archivo WAV listo para reproducir con `aplay`.

Medicion en la Pi 5 (es_AR-daniela-high): ~6.1 s por CLI desde que se
lanza hasta que el WAV esta escrito; 1.88 s solo la carga del modelo desde
Python. Casi todo es carga del modelo y arranque de onnxruntime. Para una alerta de somnolencia ese retardo es inaceptable, por
eso el diseno separa dos momentos:

    ARRANQUE (precalentar)                 VIAJE (obtener_wav)
    ----------------------                 -------------------
    carga el modelo UNA vez                el WAV ya existe en cache
    sintetiza las frases que falten   ->   se devuelve la ruta al instante
    las guarda en Neuro_voz/cache/         (solo queda el aplay)

Arquitectura (costura de hardware/modelo, igual que el buzzer):

    SintetizadorVoz  ->  MotorTTS (abstracto)
                           |-- MotorPiper     (real: piper-tts + modelo .onnx)
                           |-- MotorSimulado  (tests: tonos, sin modelo)

Decisiones:
  - CLAVE DE CACHE = hash(texto + voz + parametros + tamanio del modelo +
    version de formato). Si cambia la frase, la voz, la velocidad o se
    re-descarga el modelo, el nombre de archivo cambia y se regenera solo.
    Nunca suena un WAV viejo.
  - ESCRITURA ATOMICA: se escribe "<nombre>.tmp-<pid>-<hilo>", se hace
    fsync y luego os.replace(). Un corte de energia a mitad de la sintesis
    deja a lo sumo un .tmp huerfano, nunca un .wav truncado con nombre
    valido.
  - VALIDACION AL LEER: un WAV de cache que no abre, o que no tiene frames,
    se borra y se regenera.
  - SILENCIOS PROPIOS: Piper entrega un bloque de audio por oracion. Se
    agrega silencio inicial (el amplificador clase D del WM8960 puede
    comerse los primeros milisegundos al arrancar el stream I2S), silencio
    entre oraciones (separa "Alerta." de "Por favor...") y silencio final.
  - HILO-SEGURO: un Lock serializa carga del modelo y sintesis. El
    precalentado (hilo principal) y una sintesis tardia de texto
    desconocido (hilo del actuador) no compiten por el modelo.
  - TEXTO CORRUPTO: si trae U+FFFD (problema de codificacion aguas arriba)
    se rechaza con ErrorSintesis en vez de deletrear basura por el parlante.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import struct
import threading
import time
import unicodedata
import wave
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

from Neuro_voz.alertas_predefinidas import contiene_texto_corrupto

_log = logging.getLogger("NeuroDrive.Voz.Sintetizador")

# Subir este numero invalida toda la cache (si cambia como se arma el WAV).
VERSION_FORMATO_CACHE = 1

_DIR_MODULO = Path(__file__).resolve().parent


class ErrorSintesis(RuntimeError):
    """No se pudo producir el WAV (modelo ausente, texto invalido, E/S)."""


# =============================================================================
#                        CONFIGURACION
# =============================================================================


@dataclass(frozen=True)
class ConfigSintesis:
    """Parametros de sintesis. Todo lo que afecta al audio entra al hash.

    voz            : nombre del modelo Piper, sin extension
                     (busca <dir_voces>/<voz>.onnx y .onnx.json).
    length_scale   : duracion de los fonemas. 1.0 = velocidad del modelo;
                     >1 mas lento (1.25 = 25 % mas largo). None = la del
                     modelo.
    noise_scale    : variabilidad de la entonacion. None = la del modelo.
    noise_w_scale  : variabilidad de la duracion de fonemas. None = modelo.
    volumen        : ganancia aplicada por Piper (1.0 = sin cambio).
    silencio_*_s   : silencios agregados al WAV, en segundos.
    """

    voz: str = "es_AR-daniela-high"
    dir_voces: Path = _DIR_MODULO / "voces"
    dir_cache: Path = _DIR_MODULO / "cache"
    length_scale: Optional[float] = 1.0
    noise_scale: Optional[float] = None
    noise_w_scale: Optional[float] = None
    volumen: float = 1.0
    silencio_inicial_s: float = 0.15
    silencio_entre_frases_s: float = 0.35
    silencio_final_s: float = 0.10

    def __post_init__(self) -> None:
        # Normaliza rutas (acepta str desde config.yaml).
        object.__setattr__(self, "dir_voces", Path(self.dir_voces))
        object.__setattr__(self, "dir_cache", Path(self.dir_cache))

        if not self.voz or "/" in self.voz:
            raise ValueError(f"voz invalida: {self.voz!r}")
        if self.length_scale is not None and not (0.5 <= self.length_scale <= 2.5):
            raise ValueError(f"length_scale fuera de [0.5, 2.5]: {self.length_scale}")
        for nombre in ("noise_scale", "noise_w_scale"):
            v = getattr(self, nombre)
            if v is not None and not (0.0 <= v <= 2.0):
                raise ValueError(f"{nombre} fuera de [0, 2]: {v}")
        if not (0.0 < self.volumen <= 3.0):
            raise ValueError(f"volumen fuera de (0, 3]: {self.volumen}")
        for nombre in ("silencio_inicial_s", "silencio_entre_frases_s", "silencio_final_s"):
            v = getattr(self, nombre)
            if not (0.0 <= v <= 2.0):
                raise ValueError(f"{nombre} fuera de [0, 2]: {v}")

    @property
    def ruta_modelo(self) -> Path:
        return self.dir_voces / f"{self.voz}.onnx"

    @property
    def ruta_config_modelo(self) -> Path:
        return self.dir_voces / f"{self.voz}.onnx.json"

    def parametros_audio(self) -> dict:
        """Solo lo que cambia el sonido (sin rutas de carpetas)."""
        d = asdict(self)
        d.pop("dir_voces")
        d.pop("dir_cache")
        return d


# =============================================================================
#                        MOTORES TTS
# =============================================================================


@dataclass
class AudioSintetizado:
    """Salida cruda de un motor: PCM int16, una entrada por oracion."""

    sample_rate: int
    sample_width: int          # bytes por muestra (2 = int16)
    canales: int
    frases_pcm: List[bytes] = field(default_factory=list)


class MotorTTS(ABC):
    """Abstraccion del motor de sintesis."""

    @abstractmethod
    def cargar(self, config: ConfigSintesis) -> None:
        """Carga el modelo. Puede tardar varios segundos. Idempotente."""

    @abstractmethod
    def sintetizar(self, texto: str, config: ConfigSintesis) -> AudioSintetizado:
        """Sintetiza `texto`. Requiere cargar() previo."""

    def huella_modelo(self, config: ConfigSintesis) -> str:
        """Identifica la version del modelo para la clave de cache."""
        return "sin-modelo"


class MotorPiper(MotorTTS):
    """Motor real: piper-tts (OHF-Voice/piper1-gpl, API >= 1.3)."""

    def __init__(self) -> None:
        self._voz = None
        self._voz_cargada: Optional[str] = None

    def huella_modelo(self, config: ConfigSintesis) -> str:
        # Tamanio del .onnx: barato y cambia si se reemplaza el modelo.
        # (Hashear 60-110 MB en cada arranque no se justifica.)
        try:
            return f"{config.ruta_modelo.name}:{config.ruta_modelo.stat().st_size}"
        except OSError:
            return f"{config.ruta_modelo.name}:ausente"

    def cargar(self, config: ConfigSintesis) -> None:
        if self._voz is not None and self._voz_cargada == config.voz:
            return
        for ruta in (config.ruta_modelo, config.ruta_config_modelo):
            if not ruta.is_file():
                raise ErrorSintesis(
                    f"Falta {ruta}. Descargar con:\n"
                    f"  python3 -m piper.download_voices --data-dir "
                    f"{config.dir_voces} {config.voz}"
                )
        try:
            # onnxruntime avisa "GPU device discovery failed" en la Pi
            # (no hay GPU para el). Es inofensivo: se sube el umbral de log.
            import onnxruntime  # type: ignore
            onnxruntime.set_default_logger_severity(3)
        except Exception:
            pass
        try:
            from piper import PiperVoice  # import diferido: tests sin piper
        except ImportError as e:
            raise ErrorSintesis("piper-tts no instalado: pip install piper-tts") from e

        t0 = time.monotonic()
        try:
            self._voz = PiperVoice.load(
                str(config.ruta_modelo), config_path=str(config.ruta_config_modelo)
            )
        except Exception as e:
            raise ErrorSintesis(f"No se pudo cargar {config.ruta_modelo}: {e}") from e
        self._voz_cargada = config.voz
        _log.info("Modelo %s cargado en %.2f s", config.voz, time.monotonic() - t0)

    def sintetizar(self, texto: str, config: ConfigSintesis) -> AudioSintetizado:
        if self._voz is None:
            raise ErrorSintesis("MotorPiper.sintetizar() sin cargar()")
        from piper import SynthesisConfig

        syn = SynthesisConfig(
            length_scale=config.length_scale,
            noise_scale=config.noise_scale,
            noise_w_scale=config.noise_w_scale,
            volume=config.volumen,
        )
        salida: Optional[AudioSintetizado] = None
        # synthesize() entrega un AudioChunk por oracion.
        for chunk in self._voz.synthesize(texto, syn_config=syn):
            if salida is None:
                salida = AudioSintetizado(
                    sample_rate=chunk.sample_rate,
                    sample_width=chunk.sample_width,
                    canales=chunk.sample_channels,
                )
            salida.frases_pcm.append(chunk.audio_int16_bytes)
        if salida is None or not salida.frases_pcm:
            raise ErrorSintesis(f"Piper no genero audio para {texto!r}")
        return salida


class MotorSimulado(MotorTTS):
    """Motor de tests: un tono de 440 Hz por oracion, sin modelo ni piper.

    La duracion del tono escala con el largo de la oracion y con
    length_scale, asi los tests pueden verificar que el parametro llega.
    Registra cuantas cargas y sintesis hubo (para testear la cache).
    """

    SAMPLE_RATE = 22050   # mismo formato que las voces Piper "high/medium"

    def __init__(self, demora_carga_s: float = 0.0, fallar: bool = False) -> None:
        self.demora_carga_s = demora_carga_s
        self.fallar = fallar
        self.cargas = 0
        self.sintesis: List[str] = []
        self._cargado = False

    def huella_modelo(self, config: ConfigSintesis) -> str:
        return f"simulado:{config.voz}"

    def cargar(self, config: ConfigSintesis) -> None:
        if self._cargado:
            return
        time.sleep(self.demora_carga_s)
        self.cargas += 1
        self._cargado = True

    def sintetizar(self, texto: str, config: ConfigSintesis) -> AudioSintetizado:
        if self.fallar:
            raise ErrorSintesis("fallo simulado")
        self.sintesis.append(texto)
        escala = config.length_scale or 1.0
        oraciones = [o for o in re.split(r"(?<=[.!?])\s+", texto.strip()) if o]
        frases = []
        for o in oraciones:
            n = int(self.SAMPLE_RATE * 0.02 * len(o) * escala)  # 20 ms/caracter
            frases.append(b"".join(
                struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / self.SAMPLE_RATE)))
                for i in range(n)
            ))
        return AudioSintetizado(self.SAMPLE_RATE, 2, 1, frases)


# =============================================================================
#                        SINTETIZADOR CON CACHE
# =============================================================================


@dataclass
class ResumenPrecalentado:
    generados: int = 0
    reutilizados: int = 0
    fallidos: List[str] = field(default_factory=list)
    duracion_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.fallidos


def _slug(texto: str, largo: int = 28) -> str:
    """'Atención. Signos de...' -> 'atencion_signos_de_fatiga_de' (legible)."""
    s = unicodedata.normalize("NFKD", texto)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:largo].rstrip("_") or "frase"


class SintetizadorVoz:
    """Fachada: texto -> ruta de WAV en cache (sintetizando si hace falta)."""

    def __init__(self, config: Optional[ConfigSintesis] = None,
                 motor: Optional[MotorTTS] = None) -> None:
        self.config = config or ConfigSintesis()
        self.motor = motor or MotorPiper()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cache

    def ruta_cache(self, texto: str) -> Path:
        """Ruta del WAV que corresponde a `texto` con la config actual."""
        clave = json.dumps(
            {
                "formato": VERSION_FORMATO_CACHE,
                "texto": texto,
                "modelo": self.motor.huella_modelo(self.config),
                "audio": self.config.parametros_audio(),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        h = hashlib.sha256(clave.encode("utf-8")).hexdigest()[:12]
        return self.config.dir_cache / f"{_slug(texto)}_{h}.wav"

    @staticmethod
    def wav_valido(ruta: Path) -> bool:
        """El archivo abre como WAV PCM y tiene al menos un frame."""
        try:
            with wave.open(str(ruta), "rb") as w:
                return (w.getnframes() > 0 and w.getframerate() > 0
                        and w.getnchannels() > 0 and w.getsampwidth() == 2)
        except (OSError, EOFError, wave.Error):
            return False

    def esta_en_cache(self, texto: str) -> bool:
        return self.wav_valido(self.ruta_cache(texto))

    # ------------------------------------------------------------------ API

    def cargar_modelo(self) -> None:
        """Fuerza la carga del modelo (si no, se carga en la primera sintesis)."""
        with self._lock:
            self.motor.cargar(self.config)

    def obtener_wav(self, texto: str) -> Path:
        """Ruta de un WAV valido para `texto`. Sintetiza solo si no esta.

        Lanza ErrorSintesis si el texto es invalido o la sintesis falla.
        """
        texto = (texto or "").strip()
        if not texto:
            raise ErrorSintesis("texto vacio")
        if contiene_texto_corrupto(texto):
            raise ErrorSintesis(
                f"texto con caracter de reemplazo U+FFFD (codificacion rota): {texto!r}"
            )

        destino = self.ruta_cache(texto)
        if self.wav_valido(destino):          # camino rapido, sin lock
            return destino

        with self._lock:
            # Doble chequeo: otro hilo pudo generarlo mientras esperabamos.
            if self.wav_valido(destino):
                return destino
            if destino.exists():
                _log.warning("WAV de cache invalido, se regenera: %s", destino.name)
                try:
                    destino.unlink()
                except OSError:
                    pass
            self._sintetizar_a_archivo(texto, destino)
        return destino

    def precalentar(self, textos: Iterable[str]) -> ResumenPrecalentado:
        """Deja en cache todos los `textos`. No lanza: reporta fallas."""
        t0 = time.monotonic()
        r = ResumenPrecalentado()
        textos = [t.strip() for t in textos if t and t.strip()]
        pendientes = [t for t in textos if not self.esta_en_cache(t)]
        r.reutilizados = len(textos) - len(pendientes)

        # Si hay algo que sintetizar, cargar el modelo UNA vez antes del
        # bucle: si falta, se informa una sola vez y no por cada frase.
        if pendientes:
            try:
                self.cargar_modelo()
            except ErrorSintesis as e:
                _log.error("Precalentado de voz imposible: %s", e)
                r.fallidos.extend(pendientes)
                r.duracion_s = time.monotonic() - t0
                return r

        for texto in pendientes:
            try:
                self.obtener_wav(texto)
                r.generados += 1
            except ErrorSintesis as e:
                _log.error("Precalentado fallo para %r: %s", texto, e)
                r.fallidos.append(texto)
        r.duracion_s = time.monotonic() - t0
        _log.info("Cache de voz: %d generados, %d reutilizados, %d fallidos (%.2f s)",
                  r.generados, r.reutilizados, len(r.fallidos), r.duracion_s)
        return r

    def purgar_cache(self, textos_vigentes: Iterable[str]) -> int:
        """Borra WAV (y .tmp huerfanos) que no correspondan a `textos_vigentes`.

        Evita que la carpeta crezca cada vez que se cambia voz o velocidad.
        Retorna la cantidad de archivos borrados.
        """
        conservar = {self.ruta_cache(t.strip()).name for t in textos_vigentes}
        borrados = 0
        if not self.config.dir_cache.is_dir():
            return 0
        for p in self.config.dir_cache.iterdir():
            es_tmp = ".tmp-" in p.name
            if (p.suffix == ".wav" and p.name not in conservar) or es_tmp:
                try:
                    p.unlink()
                    borrados += 1
                except OSError as e:
                    _log.warning("No se pudo borrar %s: %s", p, e)
        return borrados

    # ------------------------------------------------------------ interno

    def _sintetizar_a_archivo(self, texto: str, destino: Path) -> None:
        """Sintetiza y escribe atomicamente. Llamar con self._lock tomado."""
        self.motor.cargar(self.config)
        t0 = time.monotonic()
        try:
            audio = self.motor.sintetizar(texto, self.config)
        except ErrorSintesis:
            raise
        except Exception as e:
            raise ErrorSintesis(f"Fallo de sintesis para {texto!r}: {e}") from e

        bytes_por_frame = audio.sample_width * audio.canales

        def silencio(segundos: float) -> bytes:
            return b"\x00" * (int(audio.sample_rate * segundos) * bytes_por_frame)

        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_name(
            f"{destino.name}.tmp-{os.getpid()}-{threading.get_ident()}"
        )
        try:
            with open(tmp, "wb") as f:
                with wave.open(f, "wb") as w:
                    w.setnchannels(audio.canales)
                    w.setsampwidth(audio.sample_width)
                    w.setframerate(audio.sample_rate)
                    w.writeframes(silencio(self.config.silencio_inicial_s))
                    for i, pcm in enumerate(audio.frases_pcm):
                        if i > 0:
                            w.writeframes(silencio(self.config.silencio_entre_frases_s))
                        w.writeframes(pcm)
                    w.writeframes(silencio(self.config.silencio_final_s))
                f.flush()
                os.fsync(f.fileno())          # a disco antes del rename
            os.replace(tmp, destino)          # atomico en el mismo filesystem
        except OSError as e:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise ErrorSintesis(f"No se pudo escribir {destino}: {e}") from e

        _log.info("Sintetizado %r -> %s (%.2f s)",
                  texto, destino.name, time.monotonic() - t0)
