from pathlib import Path

import os
from ollama import Client 
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader
from dotenv import load_dotenv


load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:1b")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

ollama_client = Client(host=OLLAMA_HOST)

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=Path(path))
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks
def embed_texts(texts: list[str]) -> list[list[float]]:
    response = ollama_client.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]
def chat_with_context(system: str, user: str) -> str:
    response = ollama_client.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response["message"]["content"]