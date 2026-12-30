"""
run_eval.py — Retrieval-only evaluation of Vexigent's retrievers.

Ingests eval/corpus.json into an in-memory Qdrant collection using the real
production code path (rag_service.index_documents: same chunking, MiniLM
embeddings and BM25 sparse vectors), then scores every question in
eval/questions.json with four retrievers:

  dense          MiniLM cosine similarity only
  bm25           sparse BM25 only (Qdrant IDF modifier)
  hybrid         dense + BM25 fused with Reciprocal Rank Fusion (k=60)
  hybrid+rerank  hybrid candidates re-scored by the ms-marco MiniLM cross-encoder

Metrics are computed at document level (chunks are mapped back to their doc):
recall@1/3/5 and MRR (reciprocal rank of the first relevant doc, cut at 20).

No LLM and no API key are needed. Usage:
    python eval/run_eval.py            # writes eval/results.json, prints a table
"""

import json
import os
import sys
import time
from pathlib import Path

# Windows consoles default to cp1252, which can't print the arrows below.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
os.environ.setdefault("QDRANT_URL", "")
os.environ["QDRANT_PATH"] = ":memory:"
os.environ.setdefault("JWT_SECRET", "eval-only")
sys.path.insert(0, str(HERE.parent / "backend"))

from langchain_core.documents import Document  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

import rag_service  # noqa: E402
from config import RERANK_CANDIDATES, RERANKER_MODEL, EMBEDDING_MODEL, RRF_K  # noqa: E402

TENANT = "eval"
CUTOFF = 20
MODES = ["dense", "bm25", "hybrid", "hybrid+rerank"]


def ingest(corpus):
    for doc in corpus:
        text = f"{doc['title']}. {doc['text']}"
        rag_service.index_documents([Document(page_content=text)], TENANT, doc["id"], doc["id"], "text")


def ranked_doc_ids(question: str, mode: str):
    if mode == "hybrid+rerank":
        hits = rag_service.search(TENANT, question, limit=RERANK_CANDIDATES, mode="hybrid")
        hits = rag_service.rerank(question, hits, CUTOFF)
    else:
        hits = rag_service.search(TENANT, question, limit=CUTOFF * 2, mode=mode)
    seen, out = set(), []
    for h in hits:
        d = h.payload["file_id"]
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out[:CUTOFF]


def score(ranking, relevant):
    rel = set(relevant)
    rr = next((1.0 / (i + 1) for i, d in enumerate(ranking) if d in rel), 0.0)
    return {
        "recall@1": len(rel & set(ranking[:1])) / len(rel),
        "recall@3": len(rel & set(ranking[:3])) / len(rel),
        "recall@5": len(rel & set(ranking[:5])) / len(rel),
        "mrr": rr,
    }


def mean(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 3) if rows else 0.0


def main():
    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))

    rag_service.set_client(QdrantClient(location=":memory:"))
    t0 = time.time()
    ingest(corpus)
    n_chunks = rag_service.count_chunks(TENANT)
    print(f"Indexed {len(corpus)} docs → {n_chunks} chunks in {time.time() - t0:.1f}s")

    per_question = {m: [] for m in MODES}
    for q in questions:
        for mode in MODES:
            ranking = ranked_doc_ids(q["question"], mode)
            s = score(ranking, q["relevant"])
            per_question[mode].append({"id": q["id"], "type": q["type"], "top5": ranking[:5], **s})

    metrics = {}
    for mode in MODES:
        rows = per_question[mode]
        metrics[mode] = {"all": {k: mean(rows, k) for k in ("recall@1", "recall@3", "recall@5", "mrr")}}
        for qtype in ("lexical", "semantic"):
            sub = [r for r in rows if r["type"] == qtype]
            metrics[mode][qtype] = {k: mean(sub, k) for k in ("recall@1", "recall@3", "recall@5", "mrr")}

    results = {
        "corpus_docs": len(corpus),
        "chunks": n_chunks,
        "questions": len(questions),
        "question_types": {t: sum(q["type"] == t for q in questions) for t in ("lexical", "semantic")},
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "rrf_k": RRF_K,
        "rerank_candidates": RERANK_CANDIDATES,
        "metrics": metrics,
        "per_question": per_question,
    }
    with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    for subset in ("all", "lexical", "semantic"):
        n = len(questions) if subset == "all" else results["question_types"][subset]
        print(f"\n### {subset} questions (n={n})\n")
        print("| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |")
        print("|---|---|---|---|---|")
        for mode in MODES:
            m = metrics[mode][subset]
            print(f"| {mode} | {m['recall@1']:.3f} | {m['recall@3']:.3f} | {m['recall@5']:.3f} | {m['mrr']:.3f} |")


if __name__ == "__main__":
    main()
