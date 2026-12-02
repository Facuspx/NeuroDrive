"""
Neuro_voz - Actuador de voz
===========================

Implementa ActuadorBase: el Despachador del Core le entrega los
ComandoActuador(REPRODUCIR_VOZ, mensaje_voz=...) que emite la FSM.

Flujo de un comando:

    ejecutar(cmd)                         (hilo del Despachador, debe volver YA)
      |
      |-- texto_a_pronunciar(cmd.mensaje_voz)   tabla -> texto con tildes
      |
      |-- WAV en cache? --si--> reproductor.reproducir(wav)   (no bloquea)
      |
      '-- no ------------> cola -> hilo "VozSintesis":
                              obtener_wav (Piper, segundos)
                              si el pedido sigue vigente -> reproducir

Vigencia de un pedido: cada ejecutar() y cada apagar() incrementa un
contador. Si el hilo de sintesis termina un WAV y el contador cambio
(llego otra alerta, o el conductor confirmo y vino APAGAR_TODO), ese audio
NO se reproduce: ya no corresponde.

Arranque (iniciar):
  - Verifica que la placa exista. Si no -> modo DEGRADADO: los comandos se
    descartan con un WARNING. El buzzer y la pulsera siguen funcionando.
  - Precalienta la cache EN SEGUNDO PLANO: el primer arranque con una voz
    nueva sintetiza las frases (algunos segundos), pero el sistema no lo
    espera. En los arranques siguientes los WAV ya estan y ni se carga el
    modelo.

habilitado=False: el actuador se registra igual (el Despachador no se
queja de comandos sin destino) pero no hace nada.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Set

from common.contratos import ComandoActuador, TipoComandoActuador
from NeuroDrive_Core.despachador import ActuadorBase
from Neuro_voz.alertas_predefinidas import texto_a_pronunciar, textos_a_precalentar
from Neuro_voz.reproductor import Reproductor
from Neuro_voz.sintetizador import ConfigSintesis, ErrorSintesis, SintetizadorVoz

_log = logging.getLogger("NeuroDrive.Voz.Actuador")

_SENTINELA = object()


@dataclass
class EstadisticasVoz:
    recibidos: int = 0
    desde_cache: int = 0
    sintetizados_en_vivo: int = 0
    descartados_obsoletos: int = 0
    descartados_degradado: int = 0
    desconocidos: int = 0
    errores_sintesis: int = 0


class ActuadorVoz(ActuadorBase):
    nombre = "voz"

    def __init__(self, sintetizador: SintetizadorVoz, reproductor: Reproductor,
                 habilitado: bool = True, precalentar: bool = True,
                 textos_extra: Iterable[str] = (),
                 capacidad_cola: int = 8) -> None:
        self.sintetizador = sintetizador
        self.reproductor = reproductor
        self.habilitado = habilitado
        self.precalentar = precalentar
        self.textos_extra = tuple(textos_extra)
        self.stats = EstadisticasVoz()
        self.degradado = False
        self.motivo_degradado = ""

        self._lock = threading.Lock()
        self._vigencia = 0
        self._cola: "queue.Queue[object]" = queue.Queue(maxsize=capacidad_cola)
        self._hilo_sintesis: Optional[threading.Thread] = None
        self._hilo_precalentado: Optional[threading.Thread] = None
        self._activo = False

    # ------------------------------------------------------------ contrato

    def tipos_soportados(self) -> Set[TipoComandoActuador]:
        return {TipoComandoActuador.REPRODUCIR_VOZ}

    def iniciar(self) -> None:
        with self._lock:
            if self._activo:
                return
            self._activo = True
        if not self.habilitado:
            _log.info("Voz deshabilitada por configuracion (voz.habilitada=false)")
            return

        presente = self.reproductor.dispositivo_presente()
        if presente is False:
            self._degradar(f"placa '{self.reproductor.dispositivo}' no encontrada "
                           f"(ver aplay -l y config.txt)")
        elif presente is None:
            _log.info("No se puede verificar el dispositivo %s; se asume presente",
                      self.reproductor.dispositivo)

        self._hilo_sintesis = threading.Thread(
            target=self._bucle_sintesis, name="VozSintesis", daemon=True)
        self._hilo_sintesis.start()

        if self.precalentar and not self.degradado:
            self._hilo_precalentado = threading.Thread(
                target=self._precalentar, name="VozPrecalentado", daemon=True)
            self._hilo_precalentado.start()
        _log.info("Actuador de voz iniciado (voz=%s, dispositivo=%s%s)",
                  self.sintetizador.config.voz, self.reproductor.dispositivo,
                  ", DEGRADADO" if self.degradado else "")

    def ejecutar(self, comando: ComandoActuador) -> None:
        if comando.tipo != TipoComandoActuador.REPRODUCIR_VOZ or not self.habilitado:
            return
        with self._lock:
            self.stats.recibidos += 1
            if self.degradado:
                self.stats.descartados_degradado += 1
                degradado = True
            else:
                degradado = False
                self._vigencia += 1
                vigencia = self._vigencia
        if degradado:
            _log.warning("Voz degradada (%s): se descarta %r",
                         self.motivo_degradado, comando.mensaje_voz)
            return

        texto, conocido = texto_a_pronunciar(comando.mensaje_voz or "")
        if not texto:
            _log.warning("REPRODUCIR_VOZ sin mensaje_voz: se ignora")
            return
        if not conocido:
            with self._lock:
                self.stats.desconocidos += 1
            _log.warning("Frase sin entrada en alertas_predefinidas: %r "
                         "(se sintetiza tal cual; agregarla a la tabla)", texto)

        # Camino rapido: el WAV ya existe -> solo lanzar aplay.
        if self.sintetizador.esta_en_cache(texto):
            with self._lock:
                self.stats.desde_cache += 1
            self.reproductor.reproducir(self.sintetizador.ruta_cache(texto))
            return

        # Camino lento: sintetizar en el hilo de voz. Mientras tanto se corta
        # lo que estuviera sonando (es una alerta vieja: ya no corresponde).
        self.reproductor.detener_actual()
        self._encolar((texto, vigencia))

    def apagar(self) -> None:
        with self._lock:
            self._vigencia += 1           # invalida sintesis pendientes
        self._vaciar_cola()
        self.reproductor.detener_actual()

    def detener(self) -> None:
        with self._lock:
            if not self._activo:
                return
            self._activo = False
        self.apagar()
        if self._hilo_sintesis is not None:
            self._encolar(_SENTINELA, forzar=True)
            self._hilo_sintesis.join(timeout=2.0)
        self.reproductor.cerrar()
        _log.info("Actuador de voz detenido. %s", self.stats)

    # ------------------------------------------------------------ util

    def esperar_precalentado(self, timeout: float = 60.0) -> bool:
        """Para test_voz: bloquea hasta que termine el precalentado."""
        h = self._hilo_precalentado
        if h is None:
            return True
        h.join(timeout)
        return not h.is_alive()

    # ------------------------------------------------------------ interno

    def _degradar(self, motivo: str) -> None:
        with self._lock:
            self.degradado = True
            self.motivo_degradado = motivo
        _log.error("Voz en modo DEGRADADO: %s", motivo)

    def _precalentar(self) -> None:
        textos = textos_a_precalentar(self.textos_extra)
        try:
            resumen = self.sintetizador.precalentar(textos)
        except Exception as e:  # precalentar no deberia lanzar; por las dudas
            _log.error("Precalentado de voz abortado: %s", e)
            return
        if resumen.fallidos and len(resumen.fallidos) == len(textos):
            # Ninguna frase se pudo sintetizar: falta el modelo o piper.
            self._degradar("no se pudo sintetizar ninguna frase (modelo/piper)")
        else:
            borrados = self.sintetizador.purgar_cache(textos)
            if borrados:
                _log.info("Cache de voz: %d archivos obsoletos borrados", borrados)

    def _encolar(self, item: object, forzar: bool = False) -> None:
        try:
            self._cola.put_nowait(item)
        except queue.Full:
            # Lo mas viejo pierde: el pedido nuevo es el que importa.
            try:
                self._cola.get_nowait()
            except queue.Empty:
                pass
            try:
                self._cola.put_nowait(item)
            except queue.Full:
                if forzar:
                    self._cola.put(item, timeout=1.0)

    def _vaciar_cola(self) -> None:
        while True:
            try:
                item = self._cola.get_nowait()
            except queue.Empty:
                return
            if item is _SENTINELA:        # no perder la orden de salida
                self._cola.put_nowait(item)
                return

    def _vigente(self, vigencia: int) -> bool:
        with self._lock:
            return vigencia == self._vigencia

    def _bucle_sintesis(self) -> None:
        while True:
            item = self._cola.get()
            if item is _SENTINELA:
                return
            texto, vigencia = item  # type: ignore[misc]
            if not self._vigente(vigencia):
                with self._lock:
                    self.stats.descartados_obsoletos += 1
                continue
            try:
                ruta = self.sintetizador.obtener_wav(texto)
            except ErrorSintesis as e:
                with self._lock:
                    self.stats.errores_sintesis += 1
                _log.error("No se pudo sintetizar %r: %s", texto, e)
                continue
            except Exception as e:  # el hilo de voz no muere por nada
                with self._lock:
                    self.stats.errores_sintesis += 1
                _log.exception("Error inesperado sintetizando %r: %s", texto, e)
                continue
            if not self._vigente(vigencia):
                with self._lock:
                    self.stats.descartados_obsoletos += 1
                _log.info("Sintesis de %r lista pero ya no vigente: no se reproduce",
                          texto)
                continue
            with self._lock:
                self.stats.sintetizados_en_vivo += 1
            self.reproductor.reproducir(ruta)


# =============================================================================
#                        FABRICA DESDE config.yaml
# =============================================================================


def construir_actuador_voz(cfg_voz, raiz: Path) -> ActuadorVoz:
    """Arma el ActuadorVoz real (Piper + aplay) desde la seccion [voz].

    cfg_voz: ConfigVozSeccion del config_loader (se usa por atributos, asi
             Neuro_voz no depende del cargador).
    raiz:    raiz del repo, para resolver dir_voces / dir_cache relativos.
    """
    def _abs(p: str) -> Path:
        ruta = Path(p)
        return ruta if ruta.is_absolute() else (raiz / ruta)

    config = ConfigSintesis(
        voz=cfg_voz.voz,
        dir_voces=_abs(cfg_voz.dir_voces),
        dir_cache=_abs(cfg_voz.dir_cache),
        length_scale=cfg_voz.length_scale,
        volumen=cfg_voz.volumen,
        silencio_entre_frases_s=cfg_voz.silencio_entre_frases_s,
    )
    return ActuadorVoz(
        SintetizadorVoz(config),
        Reproductor(dispositivo=cfg_voz.dispositivo),
        habilitado=cfg_voz.habilitada,
    )
