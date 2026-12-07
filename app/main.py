from contextlib import asynccontextmanager  #tool for writing code at startup and shutdown
from fastapi import FastAPI                 #to run API endpoints or web addresses
from pydantic import BaseModel              #describes what incoming data should look like

from generator import answer
from retriever import Retriever

state = {}                                  #empty dictionary to hold the retriever


@asynccontextmanager                        #enables FastAPI to handle multiple requests efficiently
async def lifespan(app):    
    state["retriever"] = Retriever()   # load models once at startup
    yield


app = FastAPI(title="Behörden-Bot", lifespan=lifespan)           #creates title of web application and calls lifespan function
                                                                 #to load the retriever


class Ask(BaseModel):
    question: str                                               #tells the API model that the input should be text


@app.get("/health")
def health():                                                   #uses GET method to check if the server is running good
    return {"status": "ok"}


@app.post("/ask")                                               #uses POST method to send question to the server
def ask(req: Ask):                                              #checks the incoming data against Ask model and tells FastAPI to send to function as request
    chunks = state["retriever"].search(req.question, k=5)
    text, sources = answer(req.question, chunks)
    return {"answer": text, "sources": sources}