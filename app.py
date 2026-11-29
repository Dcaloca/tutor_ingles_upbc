import os
import time
import tempfile
import streamlit as st
from gtts import gTTS
from pypdf import PdfReader
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURACIÓN DE PÁGINA Y ESTADO
# ==========================================
st.set_page_config(
    page_title="Asistente de Inglés - UPBC",
    layout="wide"
)

if "historial_chat" not in st.session_state:
    st.session_state.historial_chat = []
if "texto_pdf" not in st.session_state:
    st.session_state.texto_pdf = ""
if "nombre_pdf" not in st.session_state:
    st.session_state.nombre_pdf = ""
if "guia_pdf_md" not in st.session_state:
    st.session_state.guia_pdf_md = ""
if "ejercicio_actual" not in st.session_state:
    st.session_state.ejercicio_actual = None
if "puntaje" not in st.session_state:
    st.session_state.puntaje = 0
if "ultima_revision" not in st.session_state:
    st.session_state.ultima_revision = "Aquí aparecerán tus correcciones de gramática y consejos de pronunciación."
if "ultimo_audio" not in st.session_state:
    st.session_state.ultimo_audio = None

# ==========================================
# 2. GESTIÓN DE API KEY Y MODELOS ACTIVOS
# ==========================================
API_KEY_DEFAULT = st.secrets.get("GEMINI_API_KEY", "")

MODELOS_BASE = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest"
]

def obtener_cliente_gemini(api_key_usuario: str):
    llave_final = api_key_usuario.strip() if api_key_usuario and api_key_usuario.strip() else API_KEY_DEFAULT
    if not llave_final:
        raise ValueError("No hay una API Key configurada. Abre 'Configuración de API Key' arriba y pega tu llave de Google AI Studio.")
    return genai.Client(api_key=llave_final)

def obtener_modelos_disponibles(cliente_activo) -> list[str]:
    modelos = list(MODELOS_BASE)
    try:
        for m in cliente_activo.models.list():
            nombre = m.name.replace("models/", "")
            if "flash" in nombre.lower() and "image" not in nombre.lower() and "audio" not in nombre.lower():
                if nombre not in modelos:
                    modelos.append(nombre)
    except Exception:
        pass
    return modelos

def llamar_gemini_rapido(contents, schema_pydantic, api_key_usuario="", system_instruction=None, temp=0.5):
    cliente_activo = obtener_cliente_gemini(api_key_usuario)
    modelos_a_probar = obtener_modelos_disponibles(cliente_activo)
    ultimo_error = None

    for modelo in modelos_a_probar:
        try:
            config_args = {
                "response_mime_type": "application/json",
                "response_schema": schema_pydantic,
                "temperature": temp,
            }
            if system_instruction:
                config_args["system_instruction"] = system_instruction
            try:
                config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass

            return cliente_activo.models.generate_content(
                model=modelo,
                contents=contents,
                config=types.GenerateContentConfig(**config_args)
            )
        except Exception as e:
            ultimo_error = e
            time.sleep(0.5)

    raise RuntimeError(f"Error de conexión con Gemini: {ultimo_error}")

# ==========================================
# 3. CURRÍCULO DE NIVELES DE INGLÉS UPBC
# ==========================================
NIVELES_UPBC = {
    "Inglés I - III (Nivel A1 - Básico Inicial)": {
        "cefr": "A1",
        "temas": "Verbo to be, presente simple, rutinas diarias, presentaciones y vocabulario universitario básico.",
        "tono": "Usa oraciones muy cortas, claras y vocabulario cotidiano."
    },
    "Inglés IV - VI (Nivel A2 - Básico Consolidado)": {
        "cefr": "A2",
        "temas": "Pasado simple, futuro (going to/will), comparativos, superlativos y experiencias.",
        "tono": "Usa estructuras cotidianas conectadas con 'and, but, because'."
    },
    "Inglés VII - VIII (Nivel B1 - Intermedio)": {
        "cefr": "B1",
        "temas": "Presente perfecto, condicionales (0, 1 y 2), voz pasiva básica y modales.",
        "tono": "Mantén una conversación fluida y corrige usando 'En lugar de esto -> Intenta esto'."
    },
    "Inglés IX (Nivel B2 - Intermedio Alto)": {
        "cefr": "B2",
        "temas": "Tercer condicional, phrasal verbs académicos, reported speech y argumentación profesional.",
        "tono": "Usa registro académico universitario y haz preguntas de análisis."
    }
}

# ==========================================
# 4. ESQUEMAS DE RESPUESTA (PYDANTIC)
# ==========================================
class RespuestaTutorVoz(BaseModel):
    transcripcion_usuario: str = Field(
        description="Si envió audio, escribe exactamente lo que el estudiante intentó decir en inglés. Si envió texto, repite su texto."
    )
    respuesta_tutor: str = Field(
        description="Respuesta amigable y natural en inglés acorde al nivel UPBC y al enfoque elegido. Termina siempre con una pregunta corta en inglés."
    )
    tiene_errores_gramatica: bool = Field(
        description="True si hay errores de gramática o vocabulario; False si está correcto."
    )
    correccion_gramatica: str = Field(
        description="Explicación breve en español de la gramática/ortografía usando 'En lugar de esto -> Intenta esto', o felicitación si está bien."
    )
    evaluacion_pronunciacion: str = Field(
        description="Si envió audio: evalúa cómo pronunció las palabras en inglés, señala qué palabras sonaron mal o poco claras y explica cómo pronunciarlas. Si envió solo texto, escribe: 'Graba un audio con el micrófono para evaluar tu pronunciación.'"
    )

class EjercicioUPBC(BaseModel):
    tema_gramatical: str = Field(description="Tema gramatical o tema del PDF evaluado.")
    pregunta: str = Field(description="Pregunta de comprensión o frase con espacio en blanco en inglés.")
    opciones: list[str] = Field(description="Exactamente 4 opciones de respuesta en inglés.")
    respuesta_correcta: str = Field(description="La opción correcta exacta (idéntica a una de las 4 opciones).")
    explicacion: str = Field(description="Explicación breve en español citando la regla o la parte del PDF donde está la respuesta.")

class GuiaEstudioPDF(BaseModel):
    resumen_ingles: str = Field(description="Resumen claro del documento en inglés adaptado al nivel UPBC seleccionado.")
    glosario_clave: list[str] = Field(description="5 a 8 palabras o conceptos clave del PDF con su traducción al español.")
    preguntas_detonadoras: list[str] = Field(description="3 preguntas abiertas en inglés basadas en el PDF para iniciar conversación.")

def texto_a_audio_bytes(texto_ingles: str, es_basico: bool = False):
    try:
        if not texto_ingles or not texto_ingles.strip():
            return None
        tts = gTTS(text=texto_ingles.strip(), lang='en', slow=es_basico)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tts.save(tmp.name)
            ruta = tmp.name
        with open(ruta, "rb") as f:
            datos = f.read()
        os.remove(ruta)
        return datos
    except Exception:
        return None

# ==========================================
# 5. INTERFAZ PRINCIPAL DE STREAMLIT
# ==========================================
st.title("Asistente Inteligente de Inglés - UPBC")
st.markdown("Practica conversación por texto o voz, entrena por nivel UPBC o **sube un PDF** y elige cuándo practicar sobre él.")

with st.expander("Configuración de API Key (Ingresar o cambiar clave de Gemini)", expanded=not bool(API_KEY_DEFAULT)):
    st.markdown("Pega tu clave gratuita de [Google AI Studio](https://aistudio.google.com/apikey) para activar el tutor:")
    col_k1, col_k2 = st.columns([4, 1])
    with col_k1:
        api_key_usuario = st.text_input(
            "Google Gemini API Key",
            type="password",
            placeholder="AIzaSy...",
            label_visibility="collapsed"
        )
    with col_k2:
        if st.button("Verificar Clave", use_container_width=True):
            try:
                cliente_prueba = obtener_cliente_gemini(api_key_usuario)
                list(cliente_prueba.models.list())
                st.success("API Key verificada y activa.")
            except Exception as e:
                st.error(f"Error: {e}")

col_s1, col_s2, col_s3 = st.columns([2, 2, 1])
with col_s1:
    nivel_upbc = st.selectbox("1. Materia / Nivel Actual en UPBC", list(NIVELES_UPBC.keys()), index=1)
with col_s2:
    modo_enfoque = st.radio(
        "2. ¿Sobre qué quieres que te pregunte hoy?",
        ["Tema General UPBC", "Basado en mi PDF", "Mixto (PDF + Tema General)"],
        horizontal=True
    )
with col_s3:
    st.metric("PDF en memoria", st.session_state.nombre_pdf if st.session_state.nombre_pdf else "Ninguno")

tab1, tab2, tab3 = st.tabs([
    "1. Conversación, Gramática y Pronunciación",
    "2. Ejercicios (Nivel UPBC o PDF)",
    "3. Base de Conocimientos (Subir PDF)"
])

# --- PESTAÑA 1: CONVERSACIÓN ---
with tab1:
    col_chat, col_rev = st.columns([2, 1])

    with col_chat:
        contenedor_chat = st.container(height=360)
        with contenedor_chat:
            for msg in st.session_state.historial_chat:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

        audio_grabado = st.audio_input("Grabar voz en inglés (opcional para evaluar pronunciación)")
        texto_usuario = st.chat_input("Escribe tu mensaje en inglés aquí...")

        if st.button("Reiniciar Conversación"):
            st.session_state.historial_chat = []
            st.session_state.ultimo_audio = None
            st.session_state.ultima_revision = "Conversación reiniciada."
            st.rerun()

    with col_rev:
        st.subheader("Pronunciación y Gramática")
        if st.session_state.ultimo_audio:
            st.audio(st.session_state.ultimo_audio, format="audio/mp3", autoplay=True)
        st.markdown(st.session_state.ultima_revision)

    # Procesar entrada si el usuario envió texto o grabó audio nuevo
    entrada_detectada = texto_usuario is not None or (
        audio_grabado is not None and audio_grabado.getvalue() != st.session_state.get("ultimo_audio_enviado")
    )

    if entrada_detectada:
        if modo_enfoque in ["Basado en mi PDF", "Mixto (PDF + Tema General)"] and not st.session_state.texto_pdf:
            st.warning("Seleccionaste practicar con PDF, pero aún no has subido ninguno en la Pestaña 3.")
        else:
            with st.spinner("Analizando respuesta y pronunciación..."):
                try:
                    info_nivel = NIVELES_UPBC[nivel_upbc]
                    bloque_enfoque = ""
                    if modo_enfoque == "Basado en mi PDF":
                        bloque_enfoque = f"ENFOQUE EXCLUSIVO EN EL PDF DEL ESTUDIANTE:\n{st.session_state.texto_pdf[:12000]}"
                    elif modo_enfoque == "Mixto (PDF + Tema General)":
                        bloque_enfoque = f"ENFOQUE MIXTO (Conversación + referencias al PDF):\n{st.session_state.texto_pdf[:8000]}"
                    else:
                        bloque_enfoque = "ENFOQUE: Tema general universitario y cotidiano acorde al nivel."

                    instrucciones = f"""
                    Eres un coach oficial de inglés y pronunciación para estudiantes de la UPBC.
                    Nivel: {nivel_upbc} (CEFR: {info_nivel['cefr']}). Temas: {info_nivel['temas']}.
                    {bloque_enfoque}
                    1. Si recibes AUDIO, evalúa en español la pronunciación real del estudiante y explica cómo pronunciar palabras poco claras.
                    2. Revisa gramática y vocabulario en español usando 'En lugar de esto -> Intenta esto'.
                    3. Responde en inglés acorde al nivel {info_nivel['cefr']} y termina siempre con una pregunta corta en inglés.
                    4. No utilices emojis.
                    """

                    contexto_previo = ""
                    if st.session_state.historial_chat:
                        ultimos = st.session_state.historial_chat[-4:]
                        contexto_previo = "Contexto reciente:\n" + "\n".join(
                            [f"{m['role']}: {m['content']}" for m in ultimos]
                        ) + "\n\nNuevo mensaje:\n"

                    contenidos = []
                    es_audio = False
                    if audio_grabado is not None and audio_grabado.getvalue() != st.session_state.get("ultimo_audio_enviado"):
                        es_audio = True
                        bytes_audio = audio_grabado.getvalue()
                        st.session_state.ultimo_audio_enviado = bytes_audio
                        contenidos.append(contexto_previo + "Evalúa pronunciación y gramática de este audio:")
                        contenidos.append(types.Part.from_bytes(data=bytes_audio, mime_type="audio/wav"))
                    else:
                        contenidos.append(contexto_previo + texto_usuario)

                    response = llamar_gemini_rapido(
                        contents=contenidos,
                        schema_pydantic=RespuestaTutorVoz,
                        api_key_usuario=api_key_usuario,
                        system_instruction=instrucciones,
                        temp=0.5
                    )
                    res = RespuestaTutorVoz.model_validate_json(response.text)

                    msg_user = f"[Audio]: {res.transcripcion_usuario}" if es_audio else texto_usuario
                    st.session_state.historial_chat.append({"role": "user", "content": msg_user})
                    st.session_state.historial_chat.append({"role": "assistant", "content": res.respuesta_tutor})

                    st.session_state.ultimo_audio = texto_a_audio_bytes(
                        res.respuesta_tutor, es_basico=(info_nivel["cefr"] == "A1")
                    )
                    titulo_g = "Revisión de gramática:" if res.tiene_errores_gramatica else "Gramática correcta:"
                    st.session_state.ultima_revision = (
                        f"#### {titulo_g}\n{res.correccion_gramatica}\n\n---\n\n"
                        f"#### Revisión de pronunciación:\n{res.evaluacion_pronunciacion}"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Ocurrió un problema: {e}")

# --- PESTAÑA 2: EJERCICIOS ---
with tab2:
    st.metric("Puntaje acumulado", st.session_state.puntaje)

    if st.button("Nueva Pregunta", type="primary"):
        if modo_enfoque in ["Basado en mi PDF", "Mixto (PDF + Tema General)"] and not st.session_state.texto_pdf:
            st.warning("Sube un PDF en la Pestaña 3 o cambia el enfoque arriba a 'Tema General UPBC'.")
        else:
            with st.spinner("Generando ejercicio..."):
                try:
                    info_nivel = NIVELES_UPBC[nivel_upbc]
                    if modo_enfoque == "Basado en mi PDF":
                        prompt = f"Genera una pregunta de opción múltiple (4 opciones) en inglés basada EXCLUSIVAMENTE en este PDF:\n{st.session_state.texto_pdf[:12000]}"
                    elif modo_enfoque == "Mixto (PDF + Tema General)":
                        prompt = f"Genera un ejercicio de opción múltiple (4 opciones) de {nivel_upbc} ({info_nivel['temas']}) usando vocabulario de este PDF:\n{st.session_state.texto_pdf[:8000]}"
                    else:
                        prompt = f"Genera un ejercicio breve de opción múltiple (4 opciones) para {nivel_upbc} ({info_nivel['cefr']}: {info_nivel['temas']})."

                    response = llamar_gemini_rapido(
                        contents=prompt,
                        schema_pydantic=EjercicioUPBC,
                        api_key_usuario=api_key_usuario,
                        temp=0.7
                    )
                    ej = EjercicioUPBC.model_validate_json(response.text)
                    st.session_state.ejercicio_actual = {
                        "tema": ej.tema_gramatical,
                        "pregunta": ej.pregunta,
                        "opciones": ej.opciones,
                        "correcta": ej.respuesta_correcta,
                        "explicacion": ej.explicacion,
                        "respondido": False
                    }
                except Exception as e:
                    st.error(f"Error al generar pregunta: {e}")

    ej_act = st.session_state.ejercicio_actual
    if ej_act:
        st.markdown(f"**Tema:** {ej_act['tema']}")
        st.subheader(ej_act["pregunta"])
        opcion = st.radio("Elige la respuesta correcta:", ej_act["opciones"], index=None)
        if st.button("Verificar Respuesta"):
            if opcion is None:
                st.warning("Selecciona una opción antes de verificar.")
            elif not ej_act["respondido"]:
                ej_act["respondido"] = True
                if opcion == ej_act["correcta"]:
                    st.session_state.puntaje += 10
                    st.success(f"¡Correcto! (+10 puntos)\n\n**Explicación:** {ej_act['explicacion']}")
                else:
                    st.error(f"Incorrecto. La respuesta correcta era: **{ej_act['correcta']}**\n\n**Explicación:** {ej_act['explicacion']}")

# --- PESTAÑA 3: BASE DE CONOCIMIENTO (PDF) ---
with tab3:
    st.markdown("Sube cualquier archivo **PDF** (apuntes de clase, artículos técnicos o lecturas de Inglés UPBC).")
    archivo_pdf = st.file_uploader("Selecciona tu archivo PDF", type=["pdf"])

    col_p1, col_p2 = st.columns([1, 1])
    with col_p1:
        if st.button("Cargar PDF al Tutor", type="primary"):
            if archivo_pdf is None:
                st.warning("Selecciona primero un archivo PDF.")
            else:
                with st.spinner("Leyendo PDF y preparando guía de estudio..."):
                    try:
                        lector = PdfReader(archivo_pdf)
                        paginas = [f"[Página {i}]\n{p.extract_text().strip()}" for i, p in enumerate(lector.pages[:25], 1) if p.extract_text()]
                        texto_completo = "\n\n".join(paginas)
                        if not texto_completo.strip():
                            st.error("El PDF parece ser una imagen escaneada sin texto seleccionable.")
                        else:
                            recortado = texto_completo[:18000]
                            info_nivel = NIVELES_UPBC[nivel_upbc]
                            prompt = f"Analiza este PDF para un alumno de {nivel_upbc} ({info_nivel['cefr']}). Genera resumen en inglés, vocabulario clave y 3 preguntas:\n{recortado}"
                            response = llamar_gemini_rapido(
                                contents=prompt,
                                schema_pydantic=GuiaEstudioPDF,
                                api_key_usuario=api_key_usuario,
                                temp=0.4
                            )
                            guia = GuiaEstudioPDF.model_validate_json(response.text)
                            st.session_state.texto_pdf = recortado
                            st.session_state.nombre_pdf = archivo_pdf.name
                            glosario_md = "\n".join([f"- {item}" for item in guia.glosario_clave])
                            preguntas_md = "\n".join([f"{idx}. {p}" for idx, p in enumerate(guia.preguntas_detonadoras, 1)])
                            st.session_state.guia_pdf_md = (
                                f"### Documento cargado: {archivo_pdf.name}\n\n"
                                f"**Resumen de lectura ({info_nivel['cefr']}):**\n{guia.resumen_ingles}\n\n"
                                f"**Vocabulario clave:**\n{glosario_md}\n\n"
                                f"**Preguntas sugeridas:**\n{preguntas_md}"
                            )
                            st.rerun()
                    except Exception as e:
                        st.error(f"Error al procesar PDF: {e}")

    with col_p2:
        if st.button("Quitar PDF"):
            st.session_state.texto_pdf = ""
            st.session_state.nombre_pdf = ""
            st.session_state.guia_pdf_md = ""
            st.rerun()

    if st.session_state.guia_pdf_md:
        st.markdown(st.session_state.guia_pdf_md)