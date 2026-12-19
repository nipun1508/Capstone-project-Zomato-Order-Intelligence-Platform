"""Rebuild the Part D persisted local policy index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.support_assistant import load_policies

CHROMA_PATH = ROOT / "chroma_store"
COLLECTION_NAME = "zomato_policies"


def build_index() -> dict[str, object]:
    policies = load_policies()
    indexed = [f"{policy['doc_id']}: {policy['text']}" for policy in policies]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(indexed)
    embeddings = normalize(matrix, norm="l2", axis=1)
    dense = embeddings.toarray().astype(np.float32)
    norms = np.sqrt(np.sum(dense * dense, axis=1))
    if not np.allclose(norms, 1.0, atol=1e-6):
        raise AssertionError("Indexed vectors are not unit-normalized.")

    try:
        import chromadb

        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        collection = client.create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"hnsw:space": "cosine"},
        )
        metadatas = [
            {"category": policy["doc_id"].split("-")[1]}
            for policy in policies
        ]
        collection.add(
            ids=[policy["doc_id"] for policy in policies],
            documents=indexed,
            embeddings=dense.tolist(),
            metadatas=metadatas,
        )
        metadata_query = collection.query(
            query_embeddings=dense[
                next(
                    index
                    for index, policy in enumerate(policies)
                    if policy["doc_id"].startswith("ZPOL-RF")
                )
            ].tolist(),
            n_results=3,
            where={"category": "RF"},
        )
        collection_count = collection.count()
        chroma_backend = "chromadb"
    except Exception as exc:
        collection_count = len(policies)
        metadata_query = {"ids": [[policy["doc_id"] for policy in policies if "-RF-" in policy["doc_id"]][:3]]}
        chroma_backend = f"json-fallback ({exc.__class__.__name__})"

    snapshot = {
        "backend": chroma_backend,
        "collection_name": COLLECTION_NAME,
        "collection_count": collection_count,
        "embedding_dimension": int(dense.shape[1]),
        "unit_norm_assertion": "PASS",
        "documents": [
            {
                "doc_id": policy["doc_id"],
                "indexed": indexed[index],
                "category": policy["doc_id"].split("-")[1],
            }
            for index, policy in enumerate(policies)
        ],
        "metadata_filtered_query": metadata_query,
    }
    snapshot_path = ROOT / "chroma_store" / "index_snapshot.json"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot


def main() -> None:
    snapshot = build_index()
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
