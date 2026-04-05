from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
import requests

import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Legal RAG API - Law of Contract")

# --- Configuration ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "law_of_contract"
EMBEDDING_MODEL = "all-mpnet-base-v2"

# --- Globals and Initialization ---
chroma_client = None
collection = None
embedding_model = None

@app.on_event("startup")
def startup_event():
    global chroma_client, collection, embedding_model
    try:
        chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        print("Backend initialized successfully.")
    except Exception as e:
        print(f"Error initializing backend components: {e}")

# --- Models ---
class QueryRequest(BaseModel):
    question: str

class Source(BaseModel):
    text: str
    chapter: str
    section: str
    page: int
    source_document: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]

# --- Endpoints ---
@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    if collection is None or embedding_model is None:
        raise HTTPException(status_code=500, detail="Database or model not initialized properly.")

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # 1. Embed query
    query_embedding = embedding_model.encode([question]).tolist()

    # 2. Retrieve top-k chunks
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    if not results['documents'][0]:
        return QueryResponse(answer="Not found in the provided source.", sources=[])

    # Extract retrieved context
    docs = results['documents'][0]
    metadatas = results['metadatas'][0]

    context_text = "\n\n".join(docs)
    
    # 3. Prepare prompt
    prompt = f"""You are a strict legal assistant. Answer ONLY from the provided context below.
Always cite the chapter, section, and page at the end of your response based on the context.
If no relevant answer is found in the context, output exactly: "Not found in the provided source".
Do NOT hallucinate information outside the context.

Context:
{context_text}

Question:
{question}

Answer:"""

    # 4. Generate answer
    if OPENAI_API_KEY:
        # Use OpenAI (or OpenAI-compatible API)
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": "You are a helpful legal assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0
        }
        try:
            response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            raise HTTPException(status_code=502, detail=f"Failed to communicate with OpenAI API: {e}")
    else:
        # Use Ollama
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }
    
        try:
            response = requests.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            answer = response.json().get("response", "Error generating response.")
        except requests.exceptions.RequestException as e:
            raise HTTPException(status_code=502, detail=f"Failed to communicate with Ollama: {e}")

    # 5. Format sources
    sources_list = []
    for doc, meta in zip(docs, metadatas):
        sources_list.append(Source(
            text=doc,
            chapter=meta.get("chapter", "Unknown"),
            section=meta.get("section", "Unknown"),
            page=meta.get("page", 0),
            source_document=meta.get("source", "Unknown")
        ))

    return QueryResponse(answer=answer.strip(), sources=sources_list)

@app.get("/health")
def health_check():
    return {"status": "ok"}
