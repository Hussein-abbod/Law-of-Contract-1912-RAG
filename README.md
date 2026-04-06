# My Legal RAG Project - Law of Contract (1912)

Hi there! 👋 This is my student project where I built a Retrieval-Augmented Generation (RAG) system to "chat" with the classic "Law of Contract (1912)" book. 

## 🧠 How It Works

Here is a quick overview of how the system works behind the scenes:
1. **The Data**: We have the "Law of Contract (1912)" document.
2. **Vector Database (ChromaDB)**: The book's text was split into smaller chunks, converted into vector representations (embeddings), and stored in ChromaDB. When you ask a question, it searches this database for the most relevant textbook passages.
3. **Backend API (FastAPI)**: This manages the core logic. It takes your query, gets the relevant context from ChromaDB, and passes it to the AI model.
4. **Local LLM (Ollama)**: I'm using an open-source model (`gemma3:4b`) running locally via Ollama to generate an answer based *only* on the retrieved text from the book.
5. **Frontend (Gradio)**: A clean, simple web interface where you can type your questions and see the generated answers.

## 📦 Getting Started

Ensure you are using the virtual environment located in `./venv`.

### 1. Install Dependencies
```bash
# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Set up Ollama
Make sure you have [Ollama](https://ollama.com/) installed on your computer. We need to pull the language model I used:
```bash
ollama run gemma3:4b
```
*(Just leave Ollama running in the background. It will listen on `http://localhost:11434`)*

### 3. Data Ingestion (⚠️ SKIP THIS!)
**IMPORTANT: You DO NOT need to run the ingestion script!** 
I already processed the PDF and created the vector embeddings. The `chroma_db` database is completely settled and ready to go out of the box. Running it again would just waste your time and compute power!

*(If you ever wanted to recreate it from scratch, the command would be `python ingestion.py`, but again, no need to do that now.)*

### 4. Start the Backend API (FastAPI)
Let's spin up the backend server:
```bash
uvicorn backend.main:app --reload --port 8000
```
*The API usually runs at `http://localhost:8000`. You can check out the interactive API docs at `http://localhost:8000/docs`.*

### 5. Start the Frontend App (Gradio)
Open a new terminal window, activate the virtual environment again, and run my Gradio app:
```bash
.\venv\Scripts\Activate.ps1
python frontend/app.py
```
*The UI will start up on `http://localhost:8501`. Just click the link or open it in your browser to start chatting with the book!*

## 🧪 Architecture Notes
- **Data Extractor**: Exclusively pulls info from `data/Law of Contract.pdf` and its generated chunks. 
- **Strict Guidelines**: I wrote the internal prompts to strictly forbid hallucinations. The model must provide explicit metadata citations (like chapter, section, and page).

## 🔀 Using Other LLMs
I made the system flexible so anyone can test it with a different model without changing the python code. By default, it uses local Ollama with `gemma3:4b`to work offline.

To change the model (e.g. to `llama3` or `mistral`), you just edit the `.env` file at the root of the project:

```env
OLLAMA_MODEL="llama3"
# OLLAMA_URL="http://your-server-ip:11434/api/generate"

# --- For "Real" APIs like OpenAI ---
# To use OpenAI instead of Ollama, uncomment and fill your API key:
# OPENAI_API_KEY="sk-..."
# OPENAI_MODEL="gpt-4o-mini"
```

*(Just make sure you download the model first with `ollama run llama3` if you're using a local model!)*

Save the `.env` file and restart the backend. The code automatically picks up the new settings!
