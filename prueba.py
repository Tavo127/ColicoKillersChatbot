import time
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    model="google/gemma-4-e4b",
    temperature=0,
    timeout=120,
    max_retries=0,
)

t = time.time()
r = llm.invoke("Responde solo con la palabra: hola")
print("Respuesta:", repr(r.content))
print("Segundos:", time.time() - t)