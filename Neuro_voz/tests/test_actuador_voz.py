"""
test_actuador_voz.py - Tests del ActuadorVoz (logica, sin hardware).

Ejecutar (desde la raiz del repo):
    python -m Neuro_voz.tests.test_actuador_voz

Sintetizador con MotorSimulado + reproductor con backend simulado. Cubre el
contrato con el Despachador: no bloquear, ultimo gana, APAGAR_TODO, modo
degradado e integracion con DespachadorComandos real.
"""

from __future__ import annotations

import sys
import tempfile
import time
import traceback
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from common.contratos import ComandoActuador, EstadoFSM, SalidaFSM, TipoComandoActuador
from NeuroDrive_Core.despachador import DespachadorComandos
from Neuro_voz.actuador_voz import ActuadorVoz, construir_actuador_voz
from Neuro_voz.alertas_predefinidas import ALERTAS
from Neuro_voz.reproductor import BackendSimuladoReproduccion, Reproductor
from Neuro_voz.sintetizador import ConfigSintesis, MotorPiper, MotorSimulado, SintetizadorVoz

C = TipoComandoActuador
_resultados: list[tuple[str, bool, str]] = []

LEVE_FSM = "Atencion, signos de fatiga detectados"
LEVE_HABLADO = "Atención. Signos de fatiga detectados."


def _test(nombre: str):
    def wrapper(func):
        try:
            with tempfile.TemporaryDirectory() as d:
                func(Path(d))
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


def _armar(tmp: Path, motor=None, presente=True, duracion=0.3, **kw):
    sint = SintetizadorVoz(
        ConfigSintesis(dir_voces=tmp / "voces", dir_cache=tmp / "cache"),
        motor or MotorSimulado())
    be = BackendSimuladoReproduccion(duracion_s=duracion, presente=presente)
    act = ActuadorVoz(sint, Reproductor(backend=be), **kw)
    return act, sint, be


def _voz(texto: str) -> ComandoActuador:
    return ComandoActuador(tipo=C.REPRODUCIR_VOZ, mensaje_voz=texto)


def _esperar(cond, timeout=3.0, msg="condicion no cumplida"):
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError(msg)


print("\n== ActuadorVoz ==")


@_test("tipos_soportados = {REPRODUCIR_VOZ} (APAGAR_TODO llega por apagar())")
def _(tmp):
    act, _, _ = _armar(tmp)
    assert act.tipos_soportados() == {C.REPRODUCIR_VOZ}


@_test("iniciar() precalienta las alertas en segundo plano")
def _(tmp):
    act, sint, _ = _armar(tmp)
    act.iniciar()
    try:
        assert act.esperar_precalentado(10)
        for a in ALERTAS:
            assert sint.esta_en_cache(a.texto_hablado), a.clave
    finally:
        act.detener()


@_test("texto ASCII de la FSM -> reproduce el WAV de la version con tildes")
def _(tmp):
    act, sint, be = _armar(tmp)
    act.iniciar()
    try:
        act.esperar_precalentado(10)
        act.ejecutar(_voz(LEVE_FSM))
        assert be.lanzados == [sint.ruta_cache(LEVE_HABLADO)], be.lanzados
        assert act.stats.desde_cache == 1
    finally:
        act.detener()


@_test("ejecutar() no bloquea aunque haya que sintetizar (modelo lento)")
def _(tmp):
    act, sint, be = _armar(tmp, motor=MotorSimulado(demora_carga_s=0.5),
                           precalentar=False)
    act.iniciar()
    try:
        t0 = time.monotonic()
        act.ejecutar(_voz(LEVE_FSM))
        assert time.monotonic() - t0 < 0.05, "ejecutar() bloqueo"
        _esperar(lambda: be.lanzados, msg="nunca se reprodujo")
        assert act.stats.sintetizados_en_vivo == 1
    finally:
        act.detener()


@_test("frase desconocida: se sintetiza tal cual y se cuenta")
def _(tmp):
    act, sint, be = _armar(tmp, precalentar=False)
    act.iniciar()
    try:
        act.ejecutar(_voz("Mensaje de prueba."))
        _esperar(lambda: be.lanzados)
        assert be.lanzados == [sint.ruta_cache("Mensaje de prueba.")]
        assert act.stats.desconocidos == 1
    finally:
        act.detener()


@_test("APAGAR durante la sintesis: el audio NO suena al terminar")
def _(tmp):
    act, _, be = _armar(tmp, motor=MotorSimulado(demora_carga_s=0.4),
                        precalentar=False)
    act.iniciar()
    try:
        act.ejecutar(_voz(LEVE_FSM))
        time.sleep(0.1)
        act.apagar()                      # p. ej. ACK correcto -> APAGAR_TODO
        _esperar(lambda: act.stats.descartados_obsoletos == 1)
        time.sleep(0.1)
        assert be.lanzados == [], be.lanzados
    finally:
        act.detener()


@_test("ULTIMO GANA: dos alertas sin cache -> solo suena la segunda")
def _(tmp):
    act, sint, be = _armar(tmp, motor=MotorSimulado(demora_carga_s=0.3),
                           precalentar=False)
    act.iniciar()
    try:
        act.ejecutar(_voz(LEVE_FSM))
        act.ejecutar(_voz("Detente ahora, peligro de somnolencia"))
        _esperar(lambda: be.lanzados)
        time.sleep(0.2)
        assert be.lanzados == [sint.ruta_cache("Deténgase ahora. Peligro de somnolencia.")], \
            be.lanzados
    finally:
        act.detener()


@_test("ULTIMO GANA con cache: la alerta nueva corta la que sonaba")
def _(tmp):
    act, _, be = _armar(tmp, duracion=1.0)
    act.iniciar()
    try:
        act.esperar_precalentado(10)
        act.ejecutar(_voz(LEVE_FSM))
        time.sleep(0.05)
        act.ejecutar(_voz("Alerta, por favor confirme en la pulsera"))
        assert len(be.lanzados) == 2 and be.procesos[0].cortado
    finally:
        act.detener()


@_test("placa ausente -> DEGRADADO: descarta comandos, no lanza excepcion")
def _(tmp):
    act, _, be = _armar(tmp, presente=False)
    act.iniciar()
    try:
        assert act.degradado
        act.ejecutar(_voz(LEVE_FSM))
        assert be.lanzados == [] and act.stats.descartados_degradado == 1
    finally:
        act.detener()


@_test("sin modelo (MotorPiper real, carpeta vacia) -> DEGRADADO tras precalentar")
def _(tmp):
    act, _, be = _armar(tmp, motor=MotorPiper())
    act.iniciar()
    try:
        act.esperar_precalentado(10)
        assert act.degradado, "debia quedar degradado"
        act.ejecutar(_voz(LEVE_FSM))
        assert be.lanzados == []
    finally:
        act.detener()


@_test("habilitado=False: no crea hilos ni reproduce")
def _(tmp):
    act, _, be = _armar(tmp, habilitado=False)
    act.iniciar()
    act.ejecutar(_voz(LEVE_FSM))
    assert act._hilo_sintesis is None and be.lanzados == []
    act.detener()


@_test("detener() es idempotente y no deja hilos vivos")
def _(tmp):
    act, _, _ = _armar(tmp)
    act.iniciar()
    act.esperar_precalentado(10)
    act.detener()
    act.detener()
    assert not act._hilo_sintesis.is_alive()


print("\n== Integracion con el Despachador real ==")


def _salida(*comandos):
    return SalidaFSM(timestamp=1000.0, estado_actual=EstadoFSM.ALERTA_LEVE,
                     estado_anterior=EstadoFSM.PRE_ALERTA, nivel_alerta=2,
                     comandos=tuple(comandos), transicion_ocurrio=True)


@_test("Despachador rutea REPRODUCIR_VOZ al actuador y APAGAR_TODO lo corta")
def _(tmp):
    act, sint, be = _armar(tmp, duracion=2.0)
    desp = DespachadorComandos()
    desp.registrar_actuador(act)
    desp.iniciar()
    try:
        act.esperar_precalentado(10)
        desp.despachar(_salida(
            ComandoActuador(tipo=C.BUZZER_CORTO, duracion_ms=200),  # sin destino
            _voz(LEVE_FSM)))
        _esperar(lambda: be.lanzados, msg="el despachador no entrego la voz")
        assert act.reproductor.ocupado()
        desp.despachar(_salida(ComandoActuador(tipo=C.APAGAR_TODO)))
        _esperar(lambda: not act.reproductor.ocupado(), msg="APAGAR_TODO no corto")
        assert be.procesos[0].cortado
    finally:
        desp.detener()


@_test("construir_actuador_voz resuelve rutas relativas contra la raiz")
def _(tmp):
    class Cfg:  # imita ConfigVozSeccion
        habilitada = True
        voz = "es_AR-daniela-high"
        length_scale = 1.0
        volumen = 1.0
        silencio_entre_frases_s = 0.35
        dispositivo = "plughw:CARD=wm8960soundcard"
        dir_voces = "Neuro_voz/voces"
        dir_cache = "/tmp/abs_cache"
    act = construir_actuador_voz(Cfg, tmp)
    c = act.sintetizador.config
    assert c.dir_voces == tmp / "Neuro_voz" / "voces"
    assert c.dir_cache == Path("/tmp/abs_cache")
    assert act.reproductor.dispositivo == Cfg.dispositivo


fallas = [r for r in _resultados if not r[1]]
print(f"\n{len(_resultados) - len(fallas)}/{len(_resultados)} tests OK")
sys.exit(1 if fallas else 0)
