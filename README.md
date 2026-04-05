# Legal RAG System - Law of Contract (1912)

A simple, complete Retrieval-Augmented Generation (RAG) system for interrogating the "Law of Contract (1912)" book. It uses FastAPI for the backend, ChromaDB for vector retrieval (with `all-mpnet-base-v2` embeddings), Ollama (`gemma:4b`) for generation, and Gradio for the frontend.

## 📦 Requirements
Ensure you are using your virtual environment located in `./venv`.

### 1. Install Dependencies
```bash
# Activate your virtual environment
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Set up Ollama
Ensure you have [Ollama](https://ollama.com/) installed locally. Then pull the required model:
```bash
ollama run gemma3:4b
```
*(Leave Ollama running in the background. It serves an API by default on `http://localhost:11434`)*

### 3. Data Ingestion
Run the ingestion script to parse the PDF, split it into chunks, compute embeddings, and store them in the local `chroma_db` database.
```bash
# Ensure you are still in your virtual environment
python ingestion.py
```
*Depending on your hardware, processing the embeddings might take some time.*

### 4. Start the Backend API (FastAPI)
The backend manages the retrieval and generation logic.
```bash
uvicorn backend.main:app --reload --port 8000
```
*The API will be available at `http://localhost:8000`. You can see the interactive API docs at `http://localhost:8000/docs`.*

### 5. Start the Frontend (Gradio)
Open a new terminal, activate your virtual environment again, and run the Gradio app:
```bash
.\venv\Scripts\Activate.ps1
python frontend/app.py
```
*The frontend will start on `http://localhost:8501`. Open this in your browser.*

## 🧪 Architecture Details
- **Data Extractor**: Exclusively retrieves info from `data/Law of Contract.pdf`. Attempts to identify Chapter & Section heuristics line-by-line during chunking.
- **Strict Guidelines**: The internal prompt strongly prohibits hallucinations and enforces explicit metadata citation (chapter, section, page).

## 🔀 Using Other LLMs
The system is built flexibly so that anyone can use a different model or endpoint without modifying the code!
By default, the system uses your local Ollama on port `11434` with the `gemma3:4b` model.

To change the model (e.g. to `llama3` or `mistral`), you can edit the `.env` file at the root of your project:

```env
OLLAMA_MODEL="llama3"
# OLLAMA_URL="http://your-server-ip:11434/api/generate"
```

*(Make sure to download the model first with `ollama run llama3`)*

Simply save the `.env` file and restart your backend. The code automatically loads and uses these settings thanks to `python-dotenv`!
