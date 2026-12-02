"""
test_sintetizador.py - Tests del sintetizador con cache.

Ejecutar (desde la raiz del repo):
    python -m Neuro_voz.tests.test_sintetizador

Usa MotorSimulado (tonos), asi que corre sin piper, sin modelo y sin placa
de audio. Cada test trabaja en una carpeta temporal propia.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import traceback
import wave
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

from Neuro_voz.sintetizador import (
    ConfigSintesis,
    ErrorSintesis,
    MotorPiper,
    MotorSimulado,
    SintetizadorVoz,
)

_resultados: list[tuple[str, bool, str]] = []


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


def _sint(tmp: Path, motor=None, **kw) -> SintetizadorVoz:
    cfg = ConfigSintesis(dir_voces=tmp / "voces", dir_cache=tmp / "cache", **kw)
    return SintetizadorVoz(cfg, motor or MotorSimulado())


def _frames(ruta: Path) -> int:
    with wave.open(str(ruta), "rb") as w:
        return w.getnframes()


TEXTO = "Alerta. Por favor, confirme en la pulsera."

print("\n== Configuracion ==")


@_test("ConfigSintesis rechaza parametros fuera de rango")
def _(tmp):
    for kw in ({"length_scale": 0.1}, {"length_scale": 5}, {"volumen": 0},
               {"noise_scale": -1}, {"silencio_inicial_s": -0.1}, {"voz": ""},
               {"voz": "../x"}):
        try:
            ConfigSintesis(**kw)
        except ValueError:
            continue
        raise AssertionError(f"no rechazo {kw}")


@_test("ConfigSintesis acepta rutas como str (vienen de config.yaml)")
def _(tmp):
    c = ConfigSintesis(dir_voces=str(tmp), dir_cache=str(tmp / "c"))
    assert isinstance(c.dir_cache, Path)
    assert c.ruta_modelo == tmp / f"{c.voz}.onnx"


print("\n== Cache ==")


@_test("obtener_wav genera un WAV PCM valido (22050 Hz, mono, int16)")
def _(tmp):
    s = _sint(tmp)
    ruta = s.obtener_wav(TEXTO)
    assert ruta.is_file() and ruta.suffix == ".wav"
    with wave.open(str(ruta), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (22050, 1, 2)
        assert w.getnframes() > 0


@_test("segunda llamada usa la cache: no re-sintetiza ni recarga el modelo")
def _(tmp):
    m = MotorSimulado()
    s = _sint(tmp, m)
    r1 = s.obtener_wav(TEXTO)
    r2 = s.obtener_wav(TEXTO)
    assert r1 == r2
    assert len(m.sintesis) == 1 and m.cargas == 1


@_test("cache persistente: otra instancia (reinicio) reutiliza el WAV")
def _(tmp):
    _sint(tmp).obtener_wav(TEXTO)
    m2 = MotorSimulado()
    _sint(tmp, m2).obtener_wav(TEXTO)
    assert m2.sintesis == [] and m2.cargas == 0, "no debia cargar ni sintetizar"


@_test("cambiar length_scale cambia el archivo y alarga el audio")
def _(tmp):
    r1 = _sint(tmp, length_scale=1.0).obtener_wav(TEXTO)
    r2 = _sint(tmp, length_scale=1.5).obtener_wav(TEXTO)
    assert r1 != r2
    assert _frames(r2) > _frames(r1)


@_test("cambiar la voz cambia el archivo")
def _(tmp):
    r1 = _sint(tmp, voz="es_MX-claude-high").obtener_wav(TEXTO)
    r2 = _sint(tmp, voz="es_MX-ald-medium").obtener_wav(TEXTO)
    assert r1 != r2


@_test("silencios: inicial + entre oraciones + final suman los frames esperados")
def _(tmp):
    sin = _sint(tmp, silencio_inicial_s=0, silencio_entre_frases_s=0,
                silencio_final_s=0).obtener_wav(TEXTO)
    con = _sint(tmp, silencio_inicial_s=0.1, silencio_entre_frases_s=0.3,
                silencio_final_s=0.2).obtener_wav(TEXTO)
    sr = MotorSimulado.SAMPLE_RATE
    # TEXTO tiene 2 oraciones -> 1 silencio entre frases
    esperado = int(sr * 0.1) + int(sr * 0.3) + int(sr * 0.2)
    assert _frames(con) - _frames(sin) == esperado, (_frames(con), _frames(sin))


@_test("WAV de cache corrupto se detecta, se borra y se regenera")
def _(tmp):
    m = MotorSimulado()
    s = _sint(tmp, m)
    ruta = s.obtener_wav(TEXTO)
    ruta.write_bytes(b"RIFF basura")      # simula archivo truncado
    assert not s.esta_en_cache(TEXTO)
    r2 = s.obtener_wav(TEXTO)
    assert r2 == ruta and SintetizadorVoz.wav_valido(r2)
    assert len(m.sintesis) == 2


print("\n== Errores ==")


@_test("texto con U+FFFD se rechaza sin llegar al motor")
def _(tmp):
    m = MotorSimulado()
    try:
        _sint(tmp, m).obtener_wav("Atenci�n, signos")
    except ErrorSintesis:
        assert m.sintesis == [] and m.cargas == 0
        return
    raise AssertionError("no lanzo ErrorSintesis")


@_test("texto vacio o solo espacios -> ErrorSintesis")
def _(tmp):
    for t in ("", "   ", None):
        try:
            _sint(tmp).obtener_wav(t)  # type: ignore[arg-type]
        except ErrorSintesis:
            continue
        raise AssertionError(f"acepto {t!r}")


@_test("motor que falla -> ErrorSintesis, sin .wav ni .tmp en la cache")
def _(tmp):
    s = _sint(tmp, MotorSimulado(fallar=True))
    try:
        s.obtener_wav(TEXTO)
    except ErrorSintesis:
        cache = tmp / "cache"
        restos = list(cache.iterdir()) if cache.exists() else []
        assert restos == [], restos
        return
    raise AssertionError("no lanzo ErrorSintesis")


@_test("MotorPiper sin modelo -> ErrorSintesis con el comando de descarga")
def _(tmp):
    s = SintetizadorVoz(ConfigSintesis(dir_voces=tmp, dir_cache=tmp / "c"), MotorPiper())
    try:
        s.obtener_wav(TEXTO)
    except ErrorSintesis as e:
        assert "download_voices" in str(e), str(e)
        return
    raise AssertionError("no lanzo ErrorSintesis")


print("\n== Precalentado, purga y concurrencia ==")


@_test("precalentar: primero genera, despues reutiliza")
def _(tmp):
    textos = ["Uno.", "Dos.", "Tres."]
    r1 = _sint(tmp).precalentar(textos)
    assert (r1.generados, r1.reutilizados, r1.ok) == (3, 0, True)
    r2 = _sint(tmp).precalentar(textos)
    assert (r2.generados, r2.reutilizados) == (0, 3)


@_test("precalentar no lanza: informa las frases que fallaron")
def _(tmp):
    r = _sint(tmp, MotorSimulado(fallar=True)).precalentar(["Uno.", "Atenci�n"])
    assert not r.ok and len(r.fallidos) == 2


@_test("purgar_cache borra WAV obsoletos y .tmp huerfanos, conserva vigentes")
def _(tmp):
    _sint(tmp, length_scale=1.0).obtener_wav("Vieja.")
    s = _sint(tmp, length_scale=1.25)
    vigente = s.obtener_wav("Vigente.")
    (tmp / "cache" / "x.wav.tmp-1-2").write_bytes(b"")
    borrados = s.purgar_cache(["Vigente."])
    assert borrados == 2, borrados
    assert [p.name for p in (tmp / "cache").iterdir()] == [vigente.name]


@_test("8 hilos pidiendo la misma frase -> una sola sintesis, misma ruta")
def _(tmp):
    m = MotorSimulado(demora_carga_s=0.2)    # carga lenta = ventana de carrera
    s = _sint(tmp, m)
    rutas, errores = [], []

    def pedir():
        try:
            rutas.append(s.obtener_wav(TEXTO))
        except Exception as e:  # pragma: no cover
            errores.append(e)

    hilos = [threading.Thread(target=pedir) for _ in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(5)
    assert not errores, errores
    assert len(rutas) == 8 and len(set(rutas)) == 1
    assert len(m.sintesis) == 1 and m.cargas == 1, (len(m.sintesis), m.cargas)


fallas = [r for r in _resultados if not r[1]]
print(f"\n{len(_resultados) - len(fallas)}/{len(_resultados)} tests OK")
sys.exit(1 if fallas else 0)
