import time
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    model="google/gemma-4-e4b",
    temperature=0,
    timeout=120,
    max_retries=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

prompt = """Eres un asistente virtual del Instituto Tecnológico de Tepic (ITT), parte del TecNM.
Responde en texto plano y en máximo 150 palabras.
Responde únicamente utilizando conocimiento que conozcas con certeza.
Si no conoces la respuesta responde exactamente:
"No dispongo de información suficiente para responder."
Pregunta:
¿Qué carreras ofrece el ITT?
Respuesta:"""

t = time.time()
r = llm.invoke(prompt)
print("Contenido:", repr(r.content))
print("Extra:", r.additional_kwargs)
print("Metadata:", r.response_metadata)
print("Segundos:", time.time() - t)