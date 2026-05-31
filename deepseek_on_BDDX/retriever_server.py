import os
from pathlib import Path
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

from retrieval import Retriever


class QueryRequest(BaseModel):
    text: str
    top_k: int = 2


class ExampleOut(BaseModel):
    id: str
    action: str
    justification: str


app = FastAPI()

INDEX_PATH = os.environ.get("RETRIEVAL_INDEX", "bddx_examples_index.joblib")


@app.on_event("startup")
def load_index():
    global retriever
    retriever = Retriever()
    index_path = Path(INDEX_PATH)
    if index_path.exists():
        retriever.load(index_path)
        print(f"Retriever server loaded index from {index_path}")
    else:
        print(f"Retriever server: index not found at {index_path}")


@app.post("/query", response_model=List[ExampleOut])
def query(req: QueryRequest):
    global retriever
    if retriever is None:
        return []
    results = retriever.query(req.text, top_k=req.top_k)
    out = []
    for ex_id, ex in results:
        out.append({"id": ex_id, "action": ex.get("action", ""), "justification": ex.get("justification", "")})
    return out
