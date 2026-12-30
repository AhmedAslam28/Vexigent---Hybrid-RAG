# Retrieval evaluation

A small, reproducible, **retrieval-only** benchmark for Vexigent's retrievers.
No LLM and no API key are involved, so anyone can re-run it.

```bash
python eval/run_eval.py      # ~1 min on CPU after the models are downloaded
```

## What it measures

* `corpus.json` — 24 short synthetic documents on unrelated made-up topics
  (lighthouse logs, drug trials, release notes, council minutes, ...). Many
  contain rare identifiers (`ZV-338`, `E-4471`, `MSKU 448210-3`, `CVE-2031-55102`)
  and two near-duplicate pairs exist on purpose (Orbitkit v3.7.0 vs v3.8.1, two walking trails).
* `questions.json` — 50 hand-labelled questions, each mapped to its relevant doc:
  * 25 **lexical** questions that name an identifier, code or person;
  * 25 **semantic** questions that paraphrase the content with little word overlap.
* Ingestion uses the production code path (`rag_service.index_documents`: same
  sentence/token-aware chunking, MiniLM embeddings, BM25 sparse vectors) into an
  in-memory Qdrant collection. Chunks are mapped back to documents for scoring.
* Metrics: recall@1/3/5 and MRR (cut-off 20).

Retrievers:

| Name | What it is |
|---|---|
| dense | `all-MiniLM-L6-v2` cosine similarity |
| bm25 | hashed-term BM25 sparse vectors, IDF applied by Qdrant |
| hybrid | dense + BM25 fused with Reciprocal Rank Fusion (k = 60) — the app default |
| hybrid+rerank | hybrid top-30 re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` — the app default with the reranker on |

## Results (from `results.json`)

All 50 questions:

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| dense | 0.960 | 1.000 | 1.000 | 0.980 |
| bm25 | 0.820 | 0.920 | 0.940 | 0.871 |
| hybrid | 0.900 | 0.980 | 0.980 | 0.942 |
| hybrid+rerank | **1.000** | **1.000** | **1.000** | **1.000** |

Lexical questions (n=25):

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| dense | 0.920 | 1.000 | 1.000 | 0.960 |
| bm25 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | 0.960 | 1.000 | 1.000 | 0.980 |
| hybrid+rerank | 1.000 | 1.000 | 1.000 | 1.000 |

Semantic questions (n=25):

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| dense | 1.000 | 1.000 | 1.000 | 1.000 |
| bm25 | 0.640 | 0.840 | 0.880 | 0.741 |
| hybrid | 0.840 | 0.960 | 0.960 | 0.904 |
| hybrid+rerank | 1.000 | 1.000 | 1.000 | 1.000 |

## How to read this honestly

* **On this corpus, dense alone beats plain hybrid overall.** The documents are on
  completely different topics, so MiniLM nearly saturates; fusing in BM25 adds
  lexical false positives on paraphrased questions (e.g. "join a rival *firm*"
  matches "*firm* tannins" in the wine notes) and costs a few top-1 hits.
* **BM25 is perfect on identifier questions.** Dense misses two of them at rank 1
  ("form RF-27B", and "Orbitkit v3.7.0" which it confuses with v3.8.1); hybrid
  fixes the first and still ranks v3.7.0 second.
* **The cross-encoder reranker is what makes hybrid pay off here**: it recovers
  every semantic miss from the hybrid top-30 candidates (the relevant doc was
  always in that list, otherwise the reranker could not have surfaced it) while
  keeping the lexical wins. That is why the reranker is on by default.
* The corpus is small (24 docs, one chunk each) and the numbers are near the
  ceiling, so differences of one or two questions move the metrics by 0.02–0.04.
  This is a regression harness and a sanity check, **not** a claim about
  real-world accuracy. The targeted unit test
  `tests/test_hybrid.py::test_hybrid_finds_rare_keyword_that_dense_misses`
  shows the distractor-heavy case where dense alone fails and hybrid does not.
* The dataset was written once and was not adjusted after seeing results.

To evaluate on your own data, replace the two JSON files (same schema) and re-run.
