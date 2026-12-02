"""
Neuro_voz - Alertas predefinidas
================================

Traduce el texto que manda la FSM (`ComandoActuador.mensaje_voz`) al texto
que Piper tiene que pronunciar.

Por que existe esta tabla y no se usa el texto de la FSM directamente:

  1. TILDES. fsm.py escribe sus frases en ASCII ("Atencion", como todo el
     codigo del repo). El fonemizador de Piper (espeak-ng) aplica las reglas
     de acentuacion del espanol: una palabra terminada en "n" sin tilde es
     grave, asi que "Atencion" se pronuncia a-TEN-cion. Verificado con el
     fonemizador de Piper:
         "Atencion" -> atˈɛnsjon     (acento en "ten", mal)
         "Atención" -> ˌatensjˈon    (acento en "ción", bien)

  2. PAUSAS. Un punto separa oraciones; el sintetizador inserta un silencio
     configurable entre oraciones. Una coma solo produce una pausa corta.
     Para una alerta conviene "Alerta. Por favor, confirme en la pulsera."
     antes que todo de corrido.

  3. TRATAMIENTO. Todas las alertas habladas van de "usted" ("Detengase",
     "confirme"), aunque fsm.py mezcle "detente" con "confirme".

  4. DESACOPLE. La FSM decide QUE avisar; este modulo decide COMO suena.
     Se puede cambiar la redaccion hablada sin tocar ni re-testear la FSM.

La busqueda es tolerante: se normaliza el texto (minusculas, sin tildes, sin
signos de puntuacion, espacios colapsados) antes de comparar. Si la FSM
agrega una tilde o cambia una coma, la alerta se sigue encontrando.

Texto desconocido: se devuelve tal cual (marcado como no conocido) para que
el actuador lo sintetice igual y loguee un WARNING. Nunca se pierde un aviso.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

# Caracter de reemplazo Unicode: aparece cuando un texto paso por una
# conversion de codificacion rota (p. ej. terminal en Latin-1 con datos
# UTF-8). Si llega a Piper, lo deletrea ("atensi... ene"). Se detecta aca.
CARACTER_REEMPLAZO = "�"


@dataclass(frozen=True)
class Alerta:
    """Una frase predefinida del sistema.

    clave        : identificador corto y estable (nombre de archivo, logs).
    texto_fsm    : texto EXACTO que emite fsm.py en mensaje_voz.
    texto_hablado: lo que se sintetiza (tildes, puntos para pausas).
    """

    clave: str
    texto_fsm: str
    texto_hablado: str


# -----------------------------------------------------------------------------
# Tabla de alertas. Mantener sincronizada con fsm.py: el test
# tests/test_alertas.py lee fsm.py y falla si alguna frase de REPRODUCIR_VOZ
# no tiene entrada aca.
# -----------------------------------------------------------------------------
ALERTAS: Tuple[Alerta, ...] = (
    Alerta(
        clave="alerta_leve",
        texto_fsm="Atencion, signos de fatiga detectados",
        texto_hablado="Atención. Signos de fatiga detectados.",
    ),
    Alerta(
        clave="alerta_media",
        texto_fsm="Alerta, por favor confirme en la pulsera",
        texto_hablado="Alerta. Por favor, confirme en la pulsera.",
    ),
    Alerta(
        clave="critico",
        texto_fsm="Detente ahora, peligro de somnolencia",
        texto_hablado="Deténgase ahora. Peligro de somnolencia.",
    ),
    Alerta(
        clave="fatiga_recurrente",
        texto_fsm="Fatiga recurrente detectada, detente a descansar",
        texto_hablado="Fatiga recurrente detectada. Deténgase a descansar.",
    ),
)


def normalizar(texto: str) -> str:
    """Forma canonica para comparar textos.

    "  Atención,  SIGNOS de fatiga detectados. " -> "atencion signos de fatiga detectados"

    Pasos: NFKD separa letra y tilde ("ó" -> "o" + U+0301) y se descartan
    las marcas combinantes; minusculas; todo lo que no sea letra/digito pasa
    a espacio; se colapsan los espacios.
    """
    descompuesto = unicodedata.normalize("NFKD", texto)
    sin_tildes = "".join(c for c in descompuesto if not unicodedata.combining(c))
    minusculas = sin_tildes.casefold()
    solo_palabras = re.sub(r"[^\w]+", " ", minusculas)   # \w incluye "_"
    solo_palabras = solo_palabras.replace("_", " ")
    return " ".join(solo_palabras.split())


# Indice normalizado -> Alerta, construido una vez al importar.
_INDICE: Dict[str, Alerta] = {}
for _a in ALERTAS:
    _k = normalizar(_a.texto_fsm)
    if _k in _INDICE:  # pragma: no cover - error de programacion
        raise ValueError(f"Alertas duplicadas tras normalizar: {_k!r}")
    _INDICE[_k] = _a


def contiene_texto_corrupto(texto: str) -> bool:
    """True si el texto trae el caracter de reemplazo U+FFFD."""
    return CARACTER_REEMPLAZO in texto


def buscar_alerta(texto_fsm: str) -> "Alerta | None":
    """Devuelve la Alerta que corresponde al texto de la FSM, o None."""
    return _INDICE.get(normalizar(texto_fsm))


def texto_a_pronunciar(texto_fsm: str) -> Tuple[str, bool]:
    """Texto a sintetizar para un mensaje_voz de la FSM.

    Retorna (texto, conocido):
      - conocido=True : estaba en la tabla, se devuelve texto_hablado.
      - conocido=False: no estaba; se devuelve el texto original sin
        modificar (el llamador lo sintetiza igual y loguea un WARNING).
    """
    alerta = buscar_alerta(texto_fsm)
    if alerta is not None:
        return alerta.texto_hablado, True
    return texto_fsm.strip(), False


def textos_a_precalentar(extra: Iterable[str] = ()) -> List[str]:
    """Textos hablados que conviene tener en cache antes del viaje.

    Incluye todas las alertas de la tabla mas los textos `extra` (por
    ejemplo, un mensaje de prueba). Sin duplicados, en orden estable.
    """
    vistos: Dict[str, None] = {}
    for a in ALERTAS:
        vistos.setdefault(a.texto_hablado, None)
    for t in extra:
        t = t.strip()
        if t:
            vistos.setdefault(t, None)
    return list(vistos)
