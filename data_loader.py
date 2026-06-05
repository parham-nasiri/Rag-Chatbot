import os
from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
load_dotenv()


embed_model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)
EMBED_DIM = 384

splitter = SentenceSplitter(chunk_size=500, chunk_overlap=50)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file =path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks

def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = embed_model.encode(
        texts,
        normalize_embeddings  = True
        )
    return embeddings.tolist()