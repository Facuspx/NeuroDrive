"""
test_realce_nocturno.py - Tests de RealceNocturno y de los parametros de
captura de CapturaVideo. No necesitan camara ni MediaPipe.

Ejecutar:
    cd ~/NeuroDrive
    python -m NeuroDrive_Vision.tests.test_realce_nocturno

Valida:
  1. Parametros invalidos fallan con ValueError
  2. Modo apagado: devuelve RGB identico a cvtColor, sin realce
  3. Modo siempre: realza y sube el contraste de un cuadro oscuro
  4. El cuadro de entrada no se modifica
  5. Modo auto: enciende en oscuridad, histeresis al volver la luz
  6. medir_brillo en blanco, negro y cuadro chico
  7. desde_config toma los valores del config.yaml
  8. Tiempo de preparar_rgb en 640x480 (mediana) < 15 ms
  9. CapturaVideo: el comando lleva calidad, awb, ev y metering del config
 10. CapturaVideo: --awbgains solo con awb custom
 11. CapturaVideo: flags basicos sin --mode, --awb ni --tuning-file
 12. CapturaVideo: tuning file inexistente se ignora, existente se usa
 13. CapturaVideo: cada flag queda seguido de su valor (regresion de --mode)
"""

from __future__ import annotations

import dataclasses
import os
import statistics
import sys
import tempfile
import time
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2
import numpy as np

from NeuroDrive_Core.config_loader import cargar_config, limpiar_cache
from NeuroDrive_Vision.realce_nocturno import RealceNocturno
from NeuroDrive_Vision.captura_video import CapturaVideo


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


def _cuadro_oscuro(nivel: int = 30, seed: int = 0) -> np.ndarray:
    """Cuadro BGR 480x640 oscuro con un 'rostro' de bajo contraste y ruido."""
    rng = np.random.default_rng(seed)
    f = np.full((480, 640, 3), nivel, np.uint8)
    cv2.ellipse(f, (320, 240), (110, 150), 0, 0, 360, (nivel + 12,) * 3, -1)
    cv2.ellipse(f, (280, 210), (22, 9), 0, 0, 360, (max(0, nivel - 10),) * 3, -1)
    cv2.ellipse(f, (360, 210), (22, 9), 0, 0, 360, (max(0, nivel - 10),) * 3, -1)
    ruido = rng.integers(-3, 4, f.shape, dtype=np.int16)
    return np.clip(f.astype(np.int16) + ruido, 0, 255).astype(np.uint8)


def _config(**cambios):
    limpiar_cache()
    base = cargar_config()
    if not cambios:
        return base
    return dataclasses.replace(base, vision=dataclasses.replace(base.vision, **cambios))


# =============================================================================
print("\n--- RealceNocturno ---")


@_test("Parametros invalidos fallan con ValueError")
def _():
    for kw in (dict(modo="noche"), dict(umbral_brillo=0), dict(umbral_brillo=255),
               dict(limite=0), dict(limite=41), dict(grilla=0), dict(grilla=33)):
        try:
            RealceNocturno(**kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} deberia fallar")


@_test("Modo apagado: RGB identico a cvtColor y sin realce")
def _():
    f = _cuadro_oscuro()
    r = RealceNocturno(modo="apagado")
    out = r.preparar_rgb(f)
    assert np.array_equal(out, cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    assert not r.activo and r.brillo_medio is None and r.cuadros_realzados == 0


@_test("Modo siempre: realza y sube el contraste de un cuadro oscuro")
def _():
    f = _cuadro_oscuro()
    r = RealceNocturno(modo="siempre")
    out = r.preparar_rgb(f)
    assert out.shape == f.shape and out.dtype == np.uint8
    assert r.activo and r.cuadros_realzados == 1
    std_in = float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).std())
    std_out = float(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).std())
    assert std_out > std_in * 1.5, f"contraste {std_in:.1f} -> {std_out:.1f}"


@_test("El cuadro de entrada no se modifica")
def _():
    f = _cuadro_oscuro()
    copia = f.copy()
    RealceNocturno(modo="siempre").preparar_rgb(f)
    RealceNocturno(modo="siempre").realzar_bgr(f)
    assert np.array_equal(f, copia)


@_test("Modo auto: enciende en oscuridad, histeresis al volver la luz")
def _():
    r = RealceNocturno(modo="auto", umbral_brillo=70)
    claro = np.full((480, 640, 3), 120, np.uint8)
    r.preparar_rgb(claro)
    assert not r.activo, "con brillo 120 no deberia realzar"
    r.preparar_rgb(np.full((480, 640, 3), 50, np.uint8))
    assert r.activo, "con brillo 50 deberia realzar"
    r.preparar_rgb(np.full((480, 640, 3), 75, np.uint8))
    assert r.activo, "75 esta dentro de la histeresis (70-80): sigue encendido"
    r.preparar_rgb(np.full((480, 640, 3), 85, np.uint8))
    assert not r.activo, "85 supera umbral + histeresis: se apaga"
    r.preparar_rgb(np.full((480, 640, 3), 75, np.uint8))
    assert not r.activo, "75 apagado: no vuelve a encender hasta bajar de 70"
    r.reiniciar()
    assert not r.activo and r.brillo_medio is None


@_test("medir_brillo en blanco, negro y cuadro chico")
def _():
    assert abs(RealceNocturno.medir_brillo(np.full((48, 64, 3), 255, np.uint8)) - 255) < 0.5
    assert RealceNocturno.medir_brillo(np.zeros((48, 64, 3), np.uint8)) == 0.0
    assert RealceNocturno.medir_brillo(np.full((3, 3, 3), 100, np.uint8)) > 99
    # verde pesa mas que azul (luminancia)
    verde = np.zeros((16, 16, 3), np.uint8); verde[..., 1] = 200
    azul = np.zeros((16, 16, 3), np.uint8); azul[..., 0] = 200
    assert RealceNocturno.medir_brillo(verde) > RealceNocturno.medir_brillo(azul)


@_test("desde_config toma los valores del config.yaml")
def _():
    cfg = _config(clahe_modo="auto", clahe_umbral_brillo=60, clahe_limite=3.0,
                  clahe_grilla=4)
    r = RealceNocturno.desde_config(cfg)
    assert (r.modo, r.umbral_brillo, r.limite, r.grilla) == ("auto", 60.0, 3.0, 4)


@_test("Tiempo de preparar_rgb en 640x480 (mediana) < 15 ms")
def _():
    f = _cuadro_oscuro()
    r = RealceNocturno(modo="siempre")
    tiempos = []
    for _ in range(30):
        t0 = time.perf_counter()
        r.preparar_rgb(f)
        tiempos.append((time.perf_counter() - t0) * 1000)
    med = statistics.median(tiempos)
    print(f"    mediana {med:.2f} ms")
    assert med < 15.0, f"mediana {med:.1f} ms"


# =============================================================================
print("\n--- Parametros de captura (sin camara) ---")


def _valor(cmd: list, flag: str):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


@_test("El comando lleva calidad, awb, ev y metering del config")
def _():
    cap = CapturaVideo(_config(captura_calidad_mjpeg=85, captura_ev=0.5,
                               captura_metering="spot", captura_awb="custom",
                               captura_awb_ganancias="1.8,1.8"))
    cmd = cap._construir_comando(con_flags_avanzados=True)
    assert _valor(cmd, "--quality") == "85"
    assert _valor(cmd, "--ev") == "0.5"
    assert _valor(cmd, "--metering") == "spot"
    assert _valor(cmd, "--awb") == "custom"
    assert _valor(cmd, "--awbgains") == "1.8,1.8"
    assert _valor(cmd, "--mode") == "1640:1232"
    assert cmd[-2:] == ["-o", "-"]


@_test("Cada flag con valor queda seguido de su valor (avanzado y basico)")
def _():
    # Regresion: --mode se insertaba entre "-t" y "0" y rpicam-vid rechazaba
    # el comando, asi que la captura siempre caia a modo basico.
    cap = CapturaVideo(_config(captura_ev=0.5, captura_metering="spot"))
    con_valor = {"-t", "--mode", "--width", "--height", "--framerate", "--codec",
                 "--quality", "--ev", "--metering", "--awb", "--awbgains",
                 "--tuning-file", "-o"}
    for avanzado in (True, False):
        cmd = cap._construir_comando(con_flags_avanzados=avanzado)
        assert cmd[0] == "rpicam-vid"
        i = 1
        while i < len(cmd):
            flag = cmd[i]
            assert flag.startswith("-"), f"'{flag}' quedo suelto en {cmd}"
            if flag in con_valor:
                valor = cmd[i + 1]
                assert valor == "-" or not valor.startswith("--"), \
                    f"{flag} recibe '{valor}' como valor"
                i += 2
            else:
                i += 1
        assert _valor(cmd, "-t") == "0"


@_test("Con defaults no se pasan --ev ni --metering")
def _():
    cmd = CapturaVideo(_config(captura_ev=0.0, captura_metering="centre")) \
        ._construir_comando(con_flags_avanzados=True)
    assert "--ev" not in cmd and "--metering" not in cmd


@_test("--awbgains solo con awb custom")
def _():
    cmd = CapturaVideo(_config(captura_awb="auto"))._construir_comando(True)
    assert _valor(cmd, "--awb") == "auto"
    assert "--awbgains" not in cmd


@_test("Flags basicos sin --mode, --awb ni --tuning-file, con calidad")
def _():
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        ruta = fh.name
    try:
        cap = CapturaVideo(_config(captura_tuning_file=ruta))
        cmd = cap._construir_comando(con_flags_avanzados=False)
        for flag in ("--mode", "--awb", "--awbgains", "--tuning-file"):
            assert flag not in cmd, f"{flag} no deberia estar en basico"
        assert _valor(cmd, "--quality") == "90"
        cmd_av = cap._construir_comando(con_flags_avanzados=True)
        assert _valor(cmd_av, "--tuning-file") == ruta
    finally:
        os.unlink(ruta)


@_test("Tuning file inexistente se ignora; nombre corto se busca en DIRS_TUNING")
def _():
    cap = CapturaVideo(_config(captura_tuning_file="/no/existe/x.json"))
    assert cap.tuning_file is None
    assert "--tuning-file" not in cap._construir_comando(True)

    carpeta = tempfile.mkdtemp()
    ruta = os.path.join(carpeta, "imx219_noir.json")
    open(ruta, "w").close()
    original = CapturaVideo.DIRS_TUNING
    try:
        CapturaVideo.DIRS_TUNING = ("/no/existe", carpeta)
        assert CapturaVideo._resolver_tuning_file("imx219_noir") == ruta
        assert CapturaVideo._resolver_tuning_file("imx219_noir.json") == ruta
        assert CapturaVideo._resolver_tuning_file("") is None
        assert CapturaVideo._resolver_tuning_file("otro") is None
    finally:
        CapturaVideo.DIRS_TUNING = original
        os.unlink(ruta)
        os.rmdir(carpeta)


# =============================================================================

def _resumen() -> int:
    total = len(_resultados)
    pasaron = sum(1 for _, ok, _ in _resultados if ok)
    fallaron = total - pasaron
    print("\n" + "=" * 60)
    print(f"  Resumen: {pasaron}/{total} tests pasaron")
    if fallaron:
        print(f"  Fallaron {fallaron}:")
        for nombre, ok, err in _resultados:
            if not ok:
                print(f"    - {nombre}: {err}")
    print("=" * 60)
    return 0 if fallaron == 0 else 1


if __name__ == "__main__":
    print("=" * 60)
    print("  NeuroDrive - Tests de Realce Nocturno y parametros de captura")
    print("=" * 60)
    sys.exit(_resumen())
