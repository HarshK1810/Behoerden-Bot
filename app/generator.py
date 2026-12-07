import os

import ollama

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")                          #reads an environment variable "LLM_MODEL" which has been set earlier
                                                                          #or it uses qwen2.5:3b

SYSTEM = """You are Behörden-Bot, an assistant for people dealing with German bureaucracy.
Rules:
- Answer ONLY with information from the numbered sources below.
- Cite sources inline like [1] or [2].
- If the sources do not contain the answer, say you don't know and suggest
  contacting the responsible office. Never guess fees, deadlines or legal rules.
- Answer in the same language as the question (German or English).
- Be concise and practical: steps, documents needed, deadlines."""


def build_context(chunks):                                             #turns the result chunks into one block of text like
    return "\n\n".join(                                                #1 - Title - Link - Text(Answer)
        f"[{i}] ({c['title']} - {c['url']})\n{c['text']}" for i, c in enumerate(chunks, 1))      #enumerate because we want to start listing the chunks from 1 and not 0
                                                                                                 #because in Python list starts from 0


def answer(question, chunks):                                               #returns answer text and list of sources
    if not chunks:
        return "I couldn't find anything about this in my sources.", []     #returns this if not found anything
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{build_context(chunks)}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0.1, "num_gpu":0},
    )
    sources = [{"n": i, "title": c["title"], "url": c["url"]} for i, c in enumerate(chunks, 1)]          #this list the sources with same numbers as given by build context
    return resp["message"]["content"], sources                                                           #so that user can click on the number and directly go to that link
    #return gives the answer, context and sources