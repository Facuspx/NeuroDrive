"""
Neuro_voz - Asistente de voz "Neuro" de NeuroDrive (Rol A).

Rol A: reproduce frases predefinidas cuando la FSM del Core cambia de
estado. La FSM emite ComandoActuador(REPRODUCIR_VOZ, mensaje_voz=...) y el
Despachador se lo entrega al ActuadorVoz.

Piezas:
  - alertas_predefinidas.py : texto que manda la FSM -> texto a pronunciar
                              (con tildes y pausas correctas).
  - sintetizador.py         : Piper TTS -> WAV en cache (sintesis una sola
                              vez; en el viaje solo se reproduce).
  - reproductor.py          : aplay como subproceso cancelable. (siguiente)
  - actuador_voz.py         : ActuadorVoz(ActuadorBase). (siguiente)

El Rol B (wake word + STT + LLM) queda fuera de este paquete por ahora.
"""
