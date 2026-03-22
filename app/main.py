import os
import time
import logging
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from schemas import QueryRequest, QueryResponse
from rag_pipeline import ingest_pdf, build_rag_chain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document Chatbot",
    description="Upload a PDF and query it in natural language"
)

# Store both chain and retriever per session
active_sessions = {}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDFs supported")
    
    os.makedirs("data", exist_ok=True)
    save_path = f"data/{file.filename}"
    
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    logger.info(f"Ingesting PDF: {file.filename}")
    
    vectorstore = ingest_pdf(save_path)
    chain, retriever = build_rag_chain(vectorstore)
    
    session_id = file.filename.replace(".pdf", "")
    active_sessions[session_id] = {
        "chain": chain,
        "retriever": retriever
    }
    
    logger.info(f"PDF ready. Session ID: {session_id}")
    return {"session_id": session_id, "status": "ready"}

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    if request.session_id not in active_sessions:
        raise HTTPException(404, "Session not found. Upload a PDF first.")
    
    start = time.time()
    session = active_sessions[request.session_id]
    chain = session["chain"]
    retriever = session["retriever"]
    
    answer = chain.invoke(request.question)
    
    source_docs = retriever.invoke(request.question)
    sources = sorted(list(set([
        doc.metadata.get("page", 0)
        for doc in source_docs
    ])))
    
    latency = time.time() - start
    logger.info(f"Answered in {latency:.2f}s from pages {sources}")
    
    return QueryResponse(
        answer=answer,
        source_pages=sources,
        latency_seconds=round(latency, 2)
    )

@app.get("/health")
def health():
    return {"status": "ok", "service": "rag-chatbot"}