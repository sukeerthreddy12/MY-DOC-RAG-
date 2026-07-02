import logging
import os
import uuid
from pathlib import Path

from fastapi import FastAPI
from dotenv import load_dotenv

import inngest
import inngest.fast_api
from data_loader import load_and_chunk_pdf, embed_texts, chat_with_context
from vector_db import qdrant_storage
from custom_types import RAGupsertResult, RAGSearchResult, RAGQueryResult,RAGChunkANDSrc


load_dotenv()


def _resolve_pdf_path(raw_path: str) -> str:
    path = Path(raw_path)
    if path.is_file():
        return str(path)
    upload_dir = Path(os.getenv("UPLOAD_DIR", "uploads"))
    return str(upload_dir / path.name)


inngest_client = inngest.Inngest(
    app_id="rag_application",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(
    fn_id="RAG: Ingest-pdf",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkANDSrc:
        raw_path = ctx.event.data.get("pdf_path")
        source_id = ctx.event.data.get("source_id", raw_path)
        chunks = load_and_chunk_pdf(_resolve_pdf_path(raw_path))
        return RAGChunkANDSrc(chunks=chunks, source_id=source_id)


        
    def _upsert(chunks_and_src: RAGChunkANDSrc) -> RAGupsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}-{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id,"text": chunks[i]} for i in range(len(chunks))]
        qdrant_storage.upsert(ids, vecs, payloads)
        return RAGupsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx),output_type=RAGChunkANDSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src),output_type=RAGupsertResult)
    return ingested.model_dump()

@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]
        found = qdrant_storage.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    found = await ctx.step.run(
        "embed-and-search",
        lambda: _search(question, top_k),
        output_type=RAGSearchResult,
    )

    content_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question:\n\n"
        f"Context:\n{content_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely using the context above."
    )


    def _answer() -> RAGQueryResult:
        answer = chat_with_context(
            system="You are a helpful assistant that answers questions based on the context provided.",
            user=user_content,
        )
        return RAGQueryResult(
            answer=answer.strip(),
            sources=found.sources,
            num_contexts=len(found.contexts),
        )

    result = await ctx.step.run("llm-answer", _answer, output_type=RAGQueryResult)
    return result.model_dump()    

    

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])