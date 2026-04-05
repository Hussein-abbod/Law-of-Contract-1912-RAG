import os
import re
import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "data"
PDF_FILE = "Law of Contract.pdf"
CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "law_of_contract"
EMBEDDING_MODEL = "all-mpnet-base-v2"

def extract_and_chunk_pdf():
    pdf_path = os.path.join(DATA_DIR, PDF_FILE)
    if not os.path.exists(pdf_path):
        print(f"Error: {pdf_path} not found.")
        return []

    print(f"Loading PDF from {pdf_path}...")
    
    chunks_with_metadata = []
    current_chapter = "Unknown"
    current_section = "Unknown"
    
    # Regex patterns for Chapter and Section
    chapter_pattern = re.compile(r"^\s*(CHAPTER|Chapter)\s+[IVXLCDM0-9]+", re.IGNORECASE)
    section_pattern = re.compile(r"^\s*(SECTION|Section|SEC\.|Sec\.)\s+[IVXLCDM0-9]+", re.IGNORECASE)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for page_num, page in enumerate(pdf.pages):
            page_text = page.extract_text()
            if not page_text:
                continue
            
            # Simple line-by-line heuristic to find chapter/section
            lines = page_text.split("\n")
            for line in lines:
                if len(line) < 100: # Headers are usually short
                    if chapter_pattern.match(line):
                        current_chapter = line.strip()
                        current_section = "Unknown" # Reset section on new chapter
                    elif section_pattern.match(line):
                        current_section = line.strip()

            # We process the whole page text as chunks
            page_chunks = text_splitter.split_text(page_text)
            
            for chunk in page_chunks:
                # Add metadata
                chunks_with_metadata.append({
                    "text": chunk,
                    "metadata": {
                        "source": "Law of Contract (1912)",
                        "page": page_num + 1,
                        "chapter": current_chapter,
                        "section": current_section
                    }
                })
            
            if (page_num + 1) % 50 == 0:
                print(f"Processed {page_num + 1}/{total_pages} pages...")

    print(f"Total chunks created: {len(chunks_with_metadata)}")
    return chunks_with_metadata

def ingest_to_chroma(chunks_data):
    if not chunks_data:
        print("No chunks to ingest.")
        return

    print("Initializing ChromaDB collection...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    
    # We will use all-mpnet-base-v2 for embeddings natively in the loop
    # or use chromadb's embedding function. 
    # To keep dependencies simple, let's embed using SentenceTransformer directly.
    print(f"Loading embedding model: {EMBEDDING_MODEL} (this may take a moment to download)...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    
    # We batch insert to avoid high memory peaks
    batch_size = 100
    for i in range(0, len(chunks_data), batch_size):
        batch = chunks_data[i:i+batch_size]
        texts = [item["text"] for item in batch]
        metadatas = [item["metadata"] for item in batch]
        ids = [f"chunk_{j}" for j in range(i, i + len(batch))]
        
        # Keep embeddings creation here
        embeddings = model.encode(texts).tolist()
        
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"Ingested {min(i + batch_size, len(chunks_data))}/{len(chunks_data)} chunks...")
        
    print("Ingestion complete!")

if __name__ == "__main__":
    chunks = extract_and_chunk_pdf()
    ingest_to_chroma(chunks)
