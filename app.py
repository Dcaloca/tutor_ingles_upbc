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
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest"
]

def obtener_cliente_gemini(api_key_usuario: str):
    llave_final = api_key_usuario.strip() if api_key_usuario and api_key_usuario.strip() else API_KEY_DEFAULT
    if not llave_final:
        raise ValueError(
            "No hay una API Key configurada. Abre 'Configuración de API Key' arriba y pega tu llave de Google AI Studio."
        )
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

def validar_y_guardar_key(nueva_key: str) -> str:
    if not nueva_key or not nueva_key.strip():
        if API_KEY_DEFAULT:
            return "Estado: Usando la API Key predeterminada del sistema."
        return "Estado: Por favor pega una API Key válida de Google AI Studio (empieza con AIza...)."
    try:
        cliente_prueba = genai.Client(api_key=nueva_key.strip())
        list(cliente_prueba.models.list())
        return "Estado: API Key verificada y activa para esta sesión."
    except Exception as e:
        return f"Estado: La API Key no es válida o falló la conexión ({e})."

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
# 4. PROCESAMIENTO DE PDF (BASE DE CONOCIMIENTOS)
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

        texto_recortado = texto_completo[:18000]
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
            {contexto_pdf[:12000]}
            --- FIN DEL PDF ---
            """
        elif modo_enfoque == "Mixto (PDF + Tema General)":
            bloque_enfoque = f"""
            ENFOQUE: MIXTO (CONVERSACIÓN GENERAL + REFERENCIAS AL PDF).
            Conversa de forma natural sobre temas universitarios o cotidianos, pero conecta la plática o el vocabulario con ideas de este PDF cuando venga al caso:
            --- INICIO DEL PDF ---
            {contexto_pdf[:8000]}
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
            contenidos.append(
                contexto_previo +
                "Analiza este audio del estudiante. Evalúa su PRONUNCIACIÓN, gramática y respóndele:"
            )
            contenidos.append(types.Part.from_bytes(data=audio_bytes, mime_type=mime))
        else:
            contenidos.append(contexto_previo + texto_usuario)

        response = llamar_gemini_rapido(
            contents=contenidos,
            schema_pydantic=RespuestaTutorVoz,
            api_key_usuario=api_key_usuario,
            system_instruction=instrucciones,
            temp=0.5
        )

        resultado = RespuestaTutorVoz.model_validate_json(response.text)

        mensaje_usuario = f"[Audio]: {resultado.transcripcion_usuario}" if ruta_audio else texto_usuario
        historial_chat.append({"role": "user", "content": mensaje_usuario})
        historial_chat.append({"role": "assistant", "content": resultado.respuesta_tutor})

        audio_respuesta = texto_a_audio_seguro(
            resultado.respuesta_tutor,
            es_basico=(info_nivel["cefr"] == "A1")
        )

        titulo_gram = "Revisión de gramática:" if resultado.tiene_errores_gramatica else "Gramática correcta:"
        panel_completo = (
            f"### {titulo_gram}\n{resultado.correccion_gramatica}\n\n"
            f"---\n\n"
            f"### Revisión de pronunciación:\n{resultado.evaluacion_pronunciacion}"
        )

        return historial_chat, panel_completo, audio_respuesta, "", None

    except Exception as e:
        mensaje_error = f"**Ocurrió un problema al procesar tu mensaje:**\n`{str(e)}`\n\nVerifica tu API Key en la barra superior."
        return historial_chat, mensaje_error, None, texto_usuario, None

# ==========================================
# 6. MODO PRÁCTICA UPBC (USA EL ENFOQUE ELEGIDO)
# ==========================================
def cargar_nuevo_ejercicio(nivel_upbc, modo_enfoque, api_key_usuario, contexto_pdf):
    if modo_enfoque in ["Basado en mi PDF", "Mixto (PDF + Tema General)"] and (not contexto_pdf or not contexto_pdf.strip()):
        return (
            "### Falta cargar un PDF",
            gr.update(choices=[], value=None),
            "Sube un PDF en la Pestaña 3 o cambia el selector superior a 'Tema General UPBC'.",
            {}
        )

    try:
        info_nivel = NIVELES_UPBC[nivel_upbc]
        if modo_enfoque == "Basado en mi PDF":
            prompt = f"""
            Genera una pregunta de comprensión o vocabulario de opción múltiple (4 opciones) en inglés basada EXCLUSIVAMENTE en el siguiente PDF del estudiante.
            Adapta la redacción al nivel {nivel_upbc} ({info_nivel['cefr']}).
            DOCUMENTO:
            {contexto_pdf[:12000]}
            """
            etiqueta = "Basado en tu PDF"
        elif modo_enfoque == "Mixto (PDF + Tema General)":
            prompt = f"""
            Genera un ejercicio de opción múltiple (4 opciones) en inglés que evalúe la gramática de {nivel_upbc} ({info_nivel['cefr']}: {info_nivel['temas']}) usando vocabulario o contexto sacado de este PDF:
            {contexto_pdf[:8000]}
            """
            etiqueta = f"Mixto ({nivel_upbc} + PDF)"
        else:
            prompt = f"""
            Genera un ejercicio breve de opción múltiple (4 opciones) para la UPBC.
            Nivel: {nivel_upbc} ({info_nivel['cefr']}). Temas: {info_nivel['temas']}.
            Contexto recomendado: vida universitaria, ingeniería, negocios internacionales o situaciones cotidianas.
            """
            etiqueta = nivel_upbc

        response = llamar_gemini_rapido(
            contents=prompt,
            schema_pydantic=EjercicioUPBC,
            api_key_usuario=api_key_usuario,
            temp=0.7
        )
        ej = EjercicioUPBC.model_validate_json(response.text)
        estado_ejercicio = {
            "respuesta_correcta": ej.respuesta_correcta,
            "explicacion": ej.explicacion,
            "respondido": False
        }
        return (
            f"**Enfoque ({etiqueta}):** {ej.tema_gramatical}\n\n### Question:\n**{ej.pregunta}**",
            gr.update(choices=ej.opciones, value=None),
            "Selecciona una opción y presiona Verificar.",
            estado_ejercicio
        )
    except Exception as e:
        return f"Error al generar pregunta: {e}", gr.update(choices=[], value=None), "Verifica tu API Key e intenta de nuevo.", {}

def verificar_respuesta(opcion_elegida, estado_ejercicio, puntaje_actual):
    if not estado_ejercicio or "respuesta_correcta" not in estado_ejercicio:
        return "Primero presiona 'Nueva Pregunta'.", puntaje_actual, estado_ejercicio
    if not opcion_elegida:
        return "Selecciona una opción antes de verificar.", puntaje_actual, estado_ejercicio
    if estado_ejercicio.get("respondido"):
        return "Ya respondiste esta pregunta. Presiona 'Nueva Pregunta'.", puntaje_actual, estado_ejercicio

    estado_ejercicio["respondido"] = True
    correcta = estado_ejercicio["respuesta_correcta"]
    explicacion = estado_ejercicio["explicacion"]

    if opcion_elegida == correcta:
        puntaje_actual += 10
        mensaje = f"**¡Correcto! (+10 puntos)**\n\n**Explicación:** {explicacion}"
    else:
        mensaje = f"**Incorrecto.** La respuesta correcta era: **{correcta}**\n\n**Explicación:** {explicacion}"

    return mensaje, puntaje_actual, estado_ejercicio

# ==========================================
# 7. INTERFAZ GRÁFICA CON GRADIO
# ==========================================
with gr.Blocks(title="Tutor de Inglés y Base de Conocimiento - UPBC") as app:
    estado_pdf_texto = gr.State("")

    gr.Markdown("# Asistente Inteligente de Inglés - UPBC")
    gr.Markdown("Practica conversación por texto o voz, entrena por nivel UPBC o **sube un PDF** y elige cuándo practicar sobre él.")

    with gr.Accordion("Configuración de API Key (Opcional - Ingresar o cambiar clave de Gemini)", open=not bool(API_KEY_DEFAULT)):
        gr.Markdown("Si la cuota gratuita compartida se agota o ejecutas la app sin llave preconfigurada, pega tu clave de [Google AI Studio](https://aistudio.google.com/apikey):")
        with gr.Row():
            txt_api_key = gr.Textbox(
                placeholder="Pega aquí tu Google Gemini API Key (AIzaSy...)",
                label="Tu Google Gemini API Key",
                type="password",
                scale=4
            )
            btn_guardar_key = gr.Button("Verificar y Usar Clave", variant="secondary", scale=1)
        estado_api_key = gr.Markdown(
            value="Estado: Usando clave predeterminada activa." if API_KEY_DEFAULT else "Estado: Sin clave predeterminada. Ingresa tu API Key para comenzar."
        )

    btn_guardar_key.click(
        fn=validar_y_guardar_key,
        inputs=[txt_api_key],
        outputs=[estado_api_key]
    )

    with gr.Row():
        selector_nivel_upbc = gr.Dropdown(
            choices=list(NIVELES_UPBC.keys()),
            value="Inglés IV - VI (Nivel A2 - Básico Consolidado)",
            label="1. Materia / Nivel Actual en UPBC",
            scale=2
        )
        selector_enfoque = gr.Radio(
            choices=["Tema General UPBC", "Basado en mi PDF", "Mixto (PDF + Tema General)"],
            value="Tema General UPBC",
            label="2. ¿Sobre qué quieres que te pregunte hoy?",
            scale=2
        )
        indicador_pdf_activo = gr.Textbox(
            value="Sin documento cargado.",
            label="Archivo PDF en memoria",
            interactive=False,
            scale=1
        )

    with gr.Tabs():
        # --- PESTAÑA 1: CONVERSACIÓN ---
        with gr.TabItem("1. Conversación, Gramática y Pronunciación"):
            with gr.Row():
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="Conversación en Inglés", height=380)
                    with gr.Row():
                        txt_entrada = gr.Textbox(
                            placeholder="Escribe en inglés aquí...",
                            label="Mensaje de texto",
                            scale=3
                        )
                        audio_entrada = gr.Audio(
                            sources=["microphone"],
                            type="filepath",
                            label="Grabar voz (Pronunciación)",
                            scale=2
                        )
                    with gr.Row():
                        btn_enviar = gr.Button("Enviar al Tutor", variant="primary")
                        btn_limpiar = gr.Button("Reiniciar Chat")

                with gr.Column(scale=1):
                    audio_salida = gr.Audio(label="Escuchar pronunciación correcta del Tutor", autoplay=True)
                    panel_revision = gr.Markdown(
                        value="### Revisión de gramática y pronunciación:\n\nAquí aparecerán tus correcciones y consejos de pronunciación."
                    )

            btn_enviar.click(
                fn=procesar_interaccion_tutor,
                inputs=[txt_entrada, audio_entrada, selector_nivel_upbc, selector_enfoque, txt_api_key, estado_pdf_texto, chatbot],
                outputs=[chatbot, panel_revision, audio_salida, txt_entrada, audio_entrada]
            )
            txt_entrada.submit(
                fn=procesar_interaccion_tutor,
                inputs=[txt_entrada, audio_entrada, selector_nivel_upbc, selector_enfoque, txt_api_key, estado_pdf_texto, chatbot],
                outputs=[chatbot, panel_revision, audio_salida, txt_entrada, audio_entrada]
            )
            btn_limpiar.click(
                fn=lambda: ([], "### Revisión de gramática y pronunciación:\n\nConversación reiniciada.", None),
                outputs=[chatbot, panel_revision, audio_salida]
            )

        # --- PESTAÑA 2: EJERCICIOS ---
        with gr.TabItem("2. Ejercicios (Nivel UPBC o PDF)"):
            estado_ej = gr.State({})
            puntaje_box = gr.Number(value=0, label="Puntaje acumulado", interactive=False)
            texto_pregunta = gr.Markdown("### Presiona 'Nueva Pregunta' para comenzar.")
            opciones_radio = gr.Radio(choices=[], label="Elige la respuesta correcta:")

            with gr.Row():
                btn_verificar = gr.Button("Verificar Respuesta", variant="primary")
                btn_siguiente = gr.Button("Nueva Pregunta")

            retroalimentacion_ej = gr.Markdown("")

            btn_siguiente.click(
                fn=cargar_nuevo_ejercicio,
                inputs=[selector_nivel_upbc, selector_enfoque, txt_api_key, estado_pdf_texto],
                outputs=[texto_pregunta, opciones_radio, retroalimentacion_ej, estado_ej]
            )
            btn_verificar.click(
                fn=verificar_respuesta,
                inputs=[opciones_radio, estado_ej, puntaje_box],
                outputs=[retroalimentacion_ej, puntaje_box, estado_ej]
            )

        # --- PESTAÑA 3: BASE DE CONOCIMIENTO (PDF) ---
        with gr.TabItem("3. Base de Conocimientos (Subir PDF)"):
            gr.Markdown("Sube cualquier archivo **PDF** (apuntes de clase, artículos técnicos, lecturas de Inglés UPBC o manuales). Puedes dejarlo guardado y alternar arriba entre **Tema General UPBC**, **Basado en mi PDF** o **Mixto**.")
            with gr.Row():
                archivo_pdf_input = gr.File(
                    label="Selecciona tu archivo PDF",
                    file_types=[".pdf"],
                    scale=3
                )
                with gr.Column(scale=1):
                    btn_procesar_pdf = gr.Button("Cargar PDF al Tutor", variant="primary")
                    btn_quitar_pdf = gr.Button("Quitar PDF")

            resultado_guia_pdf = gr.Markdown("### Sube un PDF y presiona 'Cargar PDF al Tutor' para generar tu guía de estudio.")

            btn_procesar_pdf.click(
                fn=procesar_pdf_usuario,
                inputs=[archivo_pdf_input, selector_nivel_upbc, txt_api_key],
                outputs=[estado_pdf_texto, indicador_pdf_activo, resultado_guia_pdf, selector_enfoque]
            )
            btn_quitar_pdf.click(
                fn=limpiar_pdf,
                outputs=[estado_pdf_texto, indicador_pdf_activo, resultado_guia_pdf, selector_enfoque]
            )

app.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
