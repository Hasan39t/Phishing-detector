from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import uuid

import chromadb
import pandas as pd
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
DATA_CANDIDATES = [ROOT / "RAG" / "phishing_data.csv", ROOT / "RAG" / "phising_data.csv"]
DB_PATH = ROOT / ".chromadb"
COLLECTION_NAME = "phishing_rag"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def resolve_data_path() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("Reference CSV was not found in the RAG folder.")


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH), settings=Settings(allow_reset=True))
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings.tolist()


def load_reference_rows() -> list[dict[str, str]]:
    df = pd.read_csv(resolve_data_path())
    df = df.fillna("")
    return [
        {
            "type": str(row.get("Type", "")),
            "source_text": str(row.get("Source_Text", "")),
            "threat_indicator": str(row.get("Threat_Indicator", "")),
            "phishing_tactic": str(row.get("Phishing_Tactic", "")),
        }
        for _, row in df.iterrows()
    ]


def update_vector_db() -> int:
    collection = get_collection()
    existing = collection.get()
    existing_texts = {text for text in existing.get("documents", []) if text}
    existing_ids = {id_value for id_value in existing.get("ids", []) if id_value}

    new_rows = [row for row in load_reference_rows() if row["source_text"] not in existing_texts]
    if not new_rows:
        return 0

    documents = [row["source_text"] for row in new_rows]
    metadatas = [
        {
            "type": row["type"],
            "threat_indicator": row["threat_indicator"],
            "phishing_tactic": row["phishing_tactic"],
        }
        for row in new_rows
    ]

    ids = [f"row_{uuid.uuid4().hex}" for _ in new_rows]
    collection.add(ids=ids, embeddings=embed_texts(documents), documents=documents, metadatas=metadatas)
    return len(new_rows)


def get_collection_entries() -> list[dict[str, Any]]:
    collection = get_collection()
    data = collection.get()
    ids = data.get("ids", [])
    docs = data.get("documents", [])
    metas = data.get("metadatas", [])

    entries: list[dict[str, Any]] = []
    for idx, doc, meta in zip(ids, docs, metas):
        entries.append(
            {
                "id": idx,
                "text": doc,
                "type": meta.get("type", "Unknown"),
                "threat_indicator": meta.get("threat_indicator", ""),
                "phishing_tactic": meta.get("phishing_tactic", ""),
            }
        )
    return entries


def add_vector_entry(type: str, source_text: str, threat_indicator: str, phishing_tactic: str) -> bool:
    collection = get_collection()
    existing = collection.get(include=["documents"])
    if source_text in existing.get("documents", []):
        return False

    next_id = f"manual_{len(existing.get('documents', [])) + 1}"
    collection.add(
        ids=[next_id],
        embeddings=embed_texts([source_text]),
        documents=[source_text],
        metadatas=[
            {
                "type": type,
                "threat_indicator": threat_indicator,
                "phishing_tactic": phishing_tactic,
            }
        ],
    )
    return True


def delete_vector_entries(ids: list[str]) -> int:
    collection = get_collection()
    collection.delete(ids=ids)
    return len(ids)


def search_vector_entries(query: str, n_results: int = 5) -> list[dict[str, Any]]:
    collection = get_collection()
    query_embedding = embed_texts([query])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=n_results, include=["documents", "metadatas", "distances"])
    rows: list[dict[str, Any]] = []
    if results.get("documents") and results["documents"][0]:
        for doc, meta, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            rows.append(
                {
                    "similarity": round(max(0.0, 1.0 - float(distance)), 2),
                    "text": doc,
                    "type": meta.get("type", "Unknown"),
                    "threat_indicator": meta.get("threat_indicator", ""),
                    "phishing_tactic": meta.get("phishing_tactic", ""),
                }
            )
    return rows
