import os

# "ollama" = local model on your computer (private), "groq" = hosted API (used for the online demo)
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")              # Ollama model
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")    # check the model list in your Groq console
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "0"))        # model layers on the graphics card, 0 = CPU only

SYSTEM = """You are Behörden-Bot, an assistant for people dealing with German bureaucracy.
Rules:
- Answer ONLY with information from the numbered sources below.
- Cite sources inline like [1] or [2], right after the fact they support.
- If the sources do not contain the answer, say you don't know and suggest
  contacting the responsible office. Never guess fees, deadlines or legal rules.
- If the sources describe several ways to do something (e.g. online and in person), mention each of them.
- Answer in the same language as the question (German or English).
- Be concise and practical: steps, documents needed, deadlines."""


class BusyError(Exception):
    """The hosted LLM's free rate limit was reached; try again later."""


def build_context(chunks):
    return "\n\n".join(
        f"[{i}] ({c['title']} - {c['url']})\n{c['text']}" for i, c in enumerate(chunks, 1))


def _chat(messages):
    if LLM_BACKEND == "groq":
        from groq import Groq, RateLimitError
        client = Groq()  # reads the GROQ_API_KEY environment variable
        try:
            resp = client.chat.completions.create(model=GROQ_MODEL, messages=messages, temperature=0.1)
        except RateLimitError as e:
            raise BusyError("Rate limit reached") from e
        return resp.choices[0].message.content

    import ollama
    resp = ollama.chat(model=LLM_MODEL, messages=messages,
                       options={"temperature": 0.1, "num_gpu": OLLAMA_NUM_GPU})
    return resp["message"]["content"]


def answer(question, chunks):
    if not chunks:
        return "I couldn't find anything about this in my sources.", []
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Sources:\n{build_context(chunks)}\n\nQuestion: {question}"},
    ]
    text = _chat(messages)
    sources = [{"n": i, "title": c["title"], "url": c["url"]} for i, c in enumerate(chunks, 1)]
    return text, sources