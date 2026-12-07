import json
import pathlib

import chromadb                        #vector database used to store embeddings and find them
from sentence_transformers import SentenceTransformer     #loads embeddings models and converts text into vectors

EMBED_MODEL = "BAAI/bge-m3"                #embedding model
chunks = [json.loads(l) for l in pathlib.Path("data/chunks.jsonl").open(encoding="utf-8")]           #turns each line of chunks.json1 into dictionary
print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL} ...")

model = SentenceTransformer(EMBED_MODEL)
embeddings = model.encode([c["text"] for c in chunks],                           #makes list of chunk texts and encodes text into vectors
                           batch_size=16,                                        #processes 16 chunks at a time
                          normalize_embeddings=True, show_progress_bar=True)     #scales every vector to same length

client = chromadb.PersistentClient(path="data/chroma")               #creates a Chroma Database in the folder
try:
    client.delete_collection("docs")      #deletes the existing files from previous run and rebuild from scratch each run
except Exception:
    pass
col = client.create_collection("docs", metadata={"hnsw:space": "cosine"})          #tells chroma to compare vectors using Cosine Similarity
                                                                                   #"hnsw" is a search method that Chroma uses internally            
B = 500                                                   #saving the chunks in a batch of 500
for i in range(0, len(chunks), B):                        #it is a loop to save the chunks in order of 500 in every loop
    batch = chunks[i:i + B]                               #takes the next group of 500 chunks 
    col.add(                                          #list are passed in order, so that item 0 of each list belongs to the same order
        ids=[c["id"] for c in batch],                 #unique id to each chunk
        documents=[c["text"] for c in batch],         #search results give the text stored in the chunk according to query
        embeddings=embeddings[i:i + B].tolist(),      #vector embeddings used to compare query text and chunk text using cosine similarity to give relevant answers
        metadatas=[{k: c[k] for k in ("url", "title", "topic", "lang")} for c in batch],     #metadata about the text and builds a dictonary comprehension for the metadata of the chunk
    )
print("Stored", col.count(), "chunks in data/chroma") 