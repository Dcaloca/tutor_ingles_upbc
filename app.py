import os
import time
import tempfile
import gradio as gr
from gtts import gTTS
from pypdf import PdfReader
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. GESTIÓN DE API KEY Y MODELOS ACTIVOS
# ==========================================
API_KEY_DEFAULT = os.environ.get("GEMINI_API_KEY", "")

MODELOS_BASE = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest"
]

def obtener_cliente_gemini(api_key_usuario: str):
    llave_final = api_key_usuario.strip() if api_key_usuario and api_key_usuario.strip() else API_KEY_DEFAULT
    if not llave_final:
        raise ValueError(
            "No hay una API Key configurada. Abre 'Configuración de API Key' arriba y pega tu llave de Google AI Studio."
        )
    return genai.Client(api_key=llave_final)

def validar_y_guardar_key(nueva_key: str) -> str:
    if not nueva_key or not nueva_key.strip():
        if API_KEY_DEFAULT:
            return "Estado: Usando la API Key predeterminada del sistema."
        return "Estado: Por favor pega una API Key válida de Google AI Studio (empieza con AIza...)."
    try:
        cliente_prueba = genai.Client(api_key=nueva_key.strip())
        cliente_prueba.models.generate_content(model="gemini-2.5-flash-lite", contents="Hi")
        return "Estado: API Key verificada y activa para esta sesión."
    except Exception as e:
        return f"Estado: La API Key no es válida o falló la conexión ({e})."

def llamar_gemini_rapido(contents, schema_pydantic, api_key_usuario="", system_instruction=None, temp=0.5):
    cliente_activo = obtener_cliente_gemini(api_key_usuario)
    ultimo_error = None

    for modelo in MODELOS_BASE:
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

    raise RuntimeError(f"Error de conexión con Gemini: {ultimo_error}")

# ==========================================
# 2. CURRÍCULO DE NIVELES DE INGLÉS UPBC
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
# 3. ESQUEMAS DE RESPUESTA (PYDANTIC)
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
        description="Si envió audio: evalúa cómo pronunció las palabras en inglés, señala qué palabras sonaron mal o poco claras y explica cómo pronunciarlas. Si envió solo texto, escribe: 'Envía un audio por micrófono para evaluar tu pronunciación.'"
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

# ==========================================
# 4. PROCESAMIENTO DE PDF (BASE DE CONOCIENTOS)
# ==========================================
def procesar_pdf_usuario(archivo_pdf, nivel_upbc, api_key_usuario):
    if archivo_pdf is None:
        return "", "Sin documento cargado.", "", gr.update()

    try:
        lector = PdfReader(archivo_pdf.name)
        paginas_texto = []
        for i, pagina in enumerate(lector.pages[:25], 1):
            txt = pagina.extract_text() or ""
            if txt.strip():
                paginas_texto.append(f"[Página {i}]\n{txt.strip()}")

        texto_completo = "\n\n".join(paginas_texto)
        if not texto_completo.strip():
            return "", "El PDF es una imagen escaneada sin texto seleccionable.", "", gr.update()

        texto_recortado = texto_completo[:12000]
        palabras = len(texto_recortado.split())
        info_nivel = NIVELES_UPBC[nivel_upbc]

        prompt = f"""
        Analiza este documento cargado por un estudiante de la UPBC (Nivel: {nivel_upbc} - {info_nivel['cefr']}).
        Genera un resumen en inglés adaptado a su nivel, vocabulario clave del texto y 3 preguntas de comprensión en inglés.
        DOCUMENTO:
        {texto_recortado}
        """

        response = llamar_gemini_rapido(
            contents=prompt,
            schema_pydantic=GuiaEstudioPDF,
            api_key_usuario=api_key_usuario,
            temp=0.4
        )
        guia = GuiaEstudioPDF.model_validate_json(response.text)

        glosario_md = "\n".join([f"- {item}" for item in guia.glosario_clave])
        preguntas_md = "\n".join([f"{idx}. {p}" for idx, p in enumerate(guia.preguntas_detonadoras, 1)])

        reporte_md = (
            f"### Documento cargado ({len(lector.pages)} páginas | ~{palabras} palabras)\n\n"
            f"**Resumen de lectura ({info_nivel['cefr']}):**\n{guia.resumen_ingles}\n\n"
            f"**Vocabulario clave del documento:**\n{glosario_md}\n\n"
            f"**Preguntas sugeridas:**\n{preguntas_md}\n\n"
            f"*Ya puedes elegir 'Basado en mi PDF' o 'Mixto' en el selector superior cuando quieras practicar sobre esta lectura.*"
        )
        return texto_recortado, f"PDF listo: {os.path.basename(archivo_pdf.name)}", reporte_md, gr.update(value="Basado en mi PDF")

    except Exception as e:
        return "", f"Error al leer PDF: {e}", "", gr.update()

def limpiar_pdf():
    return "", "Sin documento cargado.", "Base de conocimientos limpiada.", gr.update(value="Tema General UPBC")

# ==========================================
# 5. LÓGICA DEL TUTOR CONVERSACIONAL Y VOZ
# ==========================================
def texto_a_audio_seguro(texto_ingles: str, es_basico: bool = False):
    try:
        if not texto_ingles or not texto_ingles.strip():
            return None
        tts = gTTS(text=texto_ingles.strip(), lang='en', slow=es_basico)
        archivo_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(archivo_temp.name)
        return archivo_temp.name
    except Exception:
        return None

def procesar_interaccion_tutor(texto_usuario, ruta_audio, nivel_upbc, modo_enfoque, api_key_usuario, contexto_pdf, historial_chat):
    if historial_chat is None:
        historial_chat = []

    if not texto_usuario and not ruta_audio:
        return historial_chat, "Escribe un mensaje o graba tu voz para comenzar.", None, "", None

    if modo_enfoque in ["Basado en mi PDF", "Mixto (PDF + Tema General)"] and (not contexto_pdf or not contexto_pdf.strip()):
        aviso = "Seleccionaste practicar con PDF, pero aún no has subido ninguno en la **Pestaña 3**. Sube un PDF allí o cambia el selector a **Tema General UPBC**."
        return historial_chat, aviso, None, texto_usuario, None

    try:
        info_nivel = NIVELES_UPBC[nivel_upbc]
        bloque_enfoque = ""

        if modo_enfoque == "Basado en mi PDF":
            bloque_enfoque = f"""
            ENFOQUE OBLIGATORIO: BASADO EXCLUSIVAMENTE EN EL PDF DEL ESTUDIANTE.
            Hazle preguntas de comprensión, vocabulario o análisis sobre el siguiente texto, y evalúa sus respuestas con base en este contenido sin inventar datos externos:
            --- INICIO DEL PDF ---
            {contexto_pdf[:6000]}
            --- FIN DEL PDF ---
            """
        elif modo_enfoque == "Mixto (PDF + Tema General)":
            bloque_enfoque = f"""
            ENFOQUE: MIXTO (CONVERSACIÓN GENERAL + REFERENCIAS AL PDF).
            Conversa de forma natural sobre temas universitarios o cotidianos, pero conecta la plática o el vocabulario con ideas de este PDF cuando venga al caso:
            --- INICIO DEL PDF ---
            {contexto_pdf[:4500]}
            --- FIN DEL PDF ---
            """
        else:
            bloque_enfoque = """
            ENFOQUE: TEMA GENERAL UPBC.
            Ignora cualquier documento previo y conversa sobre temas cotidianos, universitarios, cultura, tecnología o gramática acorde al nivel del estudiante.
            """

        instrucciones = f"""
        Eres un coach oficial de inglés y pronunciación para estudiantes universitarios de la UPBC.
        Nivel del estudiante: {nivel_upbc} (CEFR: {info_nivel['cefr']}).
        Temas del nivel: {info_nivel['temas']} | Guía: {info_nivel['tono']}
        {bloque_enfoque}

        REGLAS OBLIGATORIAS:
        1. Si recibes AUDIO, escucha cuidadosamente la fonética real del estudiante y señala en español qué palabras sonaron poco claras y cómo pronunciarlas.
        2. Revisa la gramática y vocabulario en español usando 'En lugar de esto -> Intenta esto'.
        3. Responde en inglés natural acorde al nivel {info_nivel['cefr']} y cierra SIEMPRE con una pregunta corta en inglés alineada al enfoque elegido ({modo_enfoque}).
        4. Sé conciso y no utilices emojis.
        """

        contexto_previo = ""
        if historial_chat:
            ultimos = historial_chat[-4:]
            contexto_previo = "Contexto reciente:\n" + "\n".join(
                [f"{m['role']}: {m['content']}" for m in ultimos]
            ) + "\n\nNuevo mensaje:\n"

        contenidos = []
        if ruta_audio:
            with open(ruta_audio, "rb") as f:
                audio_bytes = f.read()
            ext = os.path.splitext(ruta_audio)[1].lower()
            mime = "audio/mp3" if ext == ".mp3" else "audio/wav"
