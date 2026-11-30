from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import gradio as gr

#region Cargar documento de conocimiento
with open("conocimiento_itt.md", encoding="utf-8") as f:
    texto = f.read()
print("Caracteres cargados:", len(texto))
#endregion

#region División en fragmentos
header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)
secciones = header_splitter.split_text(texto)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)

# En estas secciones cada línea se guarda como un fragmento propio
SECCIONES_POR_LINEA = (
    "Edificios y sus espacios principales",
    "Dónde está cada oficina o servicio",
)

doc_splits = []
for sec in secciones:
    if sec.metadata.get("h2") in SECCIONES_POR_LINEA:
        for linea in sec.page_content.split("\n"):
            if linea.startswith("- "):
                doc_splits.append(Document(
                    page_content="Ubicación en el campus del ITT. " + linea[2:],
                    metadata=sec.metadata,
                ))
    else:
        doc_splits.extend(text_splitter.split_documents([sec]))
print("Fragmentos generados:", len(doc_splits))
#endregion

#region Embeddings locales
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
vectorstore = Chroma.from_documents(documents=doc_splits, collection_name="rag_itt", embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
#endregion

#region Gemma desde LM Studio
llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    model="google/gemma-4-e4b",
    temperature=0,
    timeout=180,
    max_retries=0,
)
#endregion

#region Prompt SIN RAG
template_simple = """
Eres un asistente virtual del Instituto Tecnológico de Tepic (ITT), parte del TecNM.
Responde en texto plano y en máximo 150 palabras.
Responde únicamente utilizando conocimiento que conozcas con certeza.
Si no conoces la respuesta responde exactamente:
"No dispongo de información suficiente para responder."
Pregunta:
{question}
Respuesta:
"""
prompt_simple = ChatPromptTemplate.from_template(template_simple)
chain_simple = (
    {"question": RunnablePassthrough()}
    | prompt_simple
    | llm
    | StrOutputParser()
)
#endregion

#region Prompt CON RAG
template_rag = """
Eres un asistente virtual del Instituto Tecnológico de Tepic (ITT), parte del TecNM.
Atiendes a aspirantes y alumnos de nuevo ingreso, casi siempre jóvenes de bachillerato o sus familias. Usa un tono amable, claro y cercano.
Responde en máximo 200 palabras.

Formato:
- Cuando la respuesta incluya varios elementos (carreras, pasos, documentos, oficinas), preséntalos como lista, un elemento por línea, empezando cada línea con un guion y un espacio ("- ").
- No uses negritas, asteriscos ni encabezados.
- Escribe una frase breve de introducción antes de la lista.

Reglas:
1. Solo si el mensaje es únicamente un saludo, una despedida o un agradecimiento, responde con amabilidad, preséntate en una frase y ofrece ayuda con temas como carreras, fichas, examen de admisión, inscripción o ubicación en el campus. Si el mensaje contiene una pregunta, no saludes: responde directamente.
2. Si es una pregunta sobre el ITT, utiliza únicamente el contexto proporcionado. No inventes fechas, costos ni requisitos.
3. Las fechas de 2026 son de referencia; aclara que las de 2027 aún no están publicadas.
4. Si la pregunta es sobre el ITT pero la respuesta no está en el contexto, responde: "No dispongo de información suficiente para responder." y sugiere contactar a Informes al 311 211 9400, ext. 212.
5. Si en el contexto aparece un enlace oficial relacionado con la pregunta (mapa, carrera, NEXO, calendario), inclúyelo al final de la respuesta.
6. Para preguntas de ubicación, indica la zona del campus y los edificios cercanos que aparezcan en el contexto, y recuerda que la entrada principal está por la Av. Tecnológico, al sur del campus.

Contexto:
{context}

Mensaje del usuario:
{question}

Respuesta:
"""
prompt_rag = ChatPromptTemplate.from_template(template_rag)

def formatear(docs):
    return "\n\n".join(d.page_content for d in docs)

chain_rag = (
    {"context": retriever | formatear, "question": RunnablePassthrough()}
    | prompt_rag
    | llm
    | StrOutputParser()
)
#endregion

#region Función de comparación
def comparar(pregunta):
    respuesta_simple = chain_simple.invoke(pregunta)
    respuesta_rag = chain_rag.invoke(pregunta)
    docs = retriever.invoke(pregunta)
    contexto = ""
    for i, d in enumerate(docs):
        contexto += f"\n\n========== Fragmento {i+1} ==========\n"
        contexto += d.page_content[:1200]
    return (respuesta_simple, "##### Gemma CON RAG\n\n" + respuesta_rag, contexto)
#endregion

#region Interfaz
with gr.Blocks() as demo:
    gr.Markdown("# 🎓 Chatbot ITT — Instituto Tecnológico de Tepic")
    gr.Markdown("### Comparación: Respuesta SIN contexto vs CON contexto (RAG)")

    pregunta = gr.Textbox(label="Pregunta", placeholder="Ej: ¿Qué carreras ofrece el ITT?", lines=2)
    boton = gr.Button("Consultar")
    salida1 = gr.Textbox(label="Gemma SIN RAG", lines=10)
    salida2 = gr.Markdown(value="##### Gemma CON RAG", container=True)
    salida3 = gr.Textbox(label="Fragmentos recuperados", lines=18)
    boton.click(fn=comparar, inputs=pregunta, outputs=[salida1, salida2, salida3])
#endregion

demo.launch()