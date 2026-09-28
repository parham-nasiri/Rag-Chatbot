# RAG PDF Chatbot

A FastAPI service that ingests PDF documents, chunks them for semantic processing, and enables question answering via LLMs.

## Architecture

1. **PDF Ingestion**: Uses `rag_ingest_pdf` to load and process PDF files.
2. **Chunking Pipeline**: `load_and_chunk_pdf` splits text into 500-token chunks with a 50-token overlap to maintain context. This overlap prevents sentences at chunk boundaries from being cut off.
3. **Embedding Layer**: `embed_texts` converts chunks into 384-dimensional vectors using the "BAAI/bge-small-en-v1.5" model. Vectors with similar semantic meaning are positioned close together in the vector space.
4. **Vector Storage**: Stores text, unique chunk IDs, and embeddings in Qdrant database.
5. **Retrieval & Inference**: User query is embedded and compared against stored vectors using **Cosine Similarity** — higher scores indicate greater semantic similarity. Retrieved context + user question are sent to Groq AI for final answer generation.

## Requirements

- Python 3.11+
- Dependencies: `pip install -r requirements.txt`

## Environment

## Running locally

1. Create and activate a virtual environment: `python -m venv .venv && source .venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `uvicorn main:app --reload`

## Storage layout

Each ingested PDF generates:
- Text chunks (500 tokens each, 50-token overlap)
- Unique chunk IDs
- Vector embeddings (384-dimensional)
- All stored in Qdrant database

## API reference

### `POST /ingest`
- **Body**: PDF file (multipart/form-data)
- **Response (200)**: `{"status": "ingested", "chunks_count": <number>}`
- **Behavior**: Calls `rag_ingest_pdf` then `load_and_chunk_pdf` to process and store the PDF.

### `POST /query`
- **Body**: `{"question": "your question here"}`
- **Response (200)**: `{"answer": "<generated response>", "sources": [<retrieved_chunks>]}`
- **Behavior**: Embeds the question, performs Cosine Similarity search in Qdrant, retrieves relevant chunks, and returns Groq-generated answer.

## Service breakdown

- `rag_ingest_pdf`: Loads and extracts text from PDF files.
- `load_and_chunk_pdf`: Splits extracted text into 500-token chunks with 50-token overlap using NLTK or similar tokenizer.
- `embed_texts`: Converts text chunks into 384-dimensional vectors using "BAAI/bge-small-en-v1.5".
- `qdrant_service`: Handles vector storage and similarity search.

## Notes

- Each chunk is **500 tokens** (roughly equivalent to words, though token definition is not exact) with a **50-token overlap** from the previous chunk to ensure sentences remain intact.
- The embedding model "BAAI/bge-small-en-v1.5" creates **384-dimensional vectors** where semantically similar text is placed close together.
- **Cosine Similarity** is used for vector comparison — higher scores indicate greater semantic relevance between the query and stored chunks.
- Retrieved context + user question are sent to **Groq AI** (LLM) to generate accurate, contextual answers.
