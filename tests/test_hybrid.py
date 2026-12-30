"""Hybrid retrieval: RRF maths, BM25 vectors, and the rare-keyword case."""

import pytest
from langchain_core.documents import Document

import rag_service
from hybrid import bm25_doc_vector, bm25_query_vector, rrf_fuse, term_id, tokenize


# ── RRF ───────────────────────────────────────────────────────────────────────

def test_rrf_scores_match_formula():
    fused = dict(rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 63)


def test_rrf_order_and_ties():
    fused = rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert [d for d, _ in fused] == ["a", "c", "b", "d"]
    # identical ranks in mirrored lists → tie, first-seen order wins
    tied = rrf_fuse([["x", "y"], ["y", "x"]], k=60)
    assert [d for d, _ in tied] == ["x", "y"]
    assert tied[0][1] == pytest.approx(tied[1][1])


def test_rrf_single_list_and_empty():
    assert [d for d, _ in rrf_fuse([["p", "q"]])] == ["p", "q"]
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rrf_document_in_both_lists_beats_single_list_top():
    # rank 2 in both lists (2/62) beats rank 1 in only one list (1/61)
    fused = rrf_fuse([["solo", "both"], ["other", "both"]], k=60)
    assert fused[0][0] == "both"


# ── BM25 sparse vectors ───────────────────────────────────────────────────────

def test_tokenize_drops_stopwords_and_keeps_codes():
    toks = tokenize("What is the warranty for part QX-7781?")
    assert "the" not in toks and "is" not in toks
    assert "qx" in toks and "7781" in toks


def test_bm25_vectors_are_sorted_unique_and_saturating():
    idx, vals = bm25_doc_vector("alpha alpha alpha alpha beta")
    assert idx == sorted(set(idx))
    weights = dict(zip(idx, vals))
    alpha, beta = weights[term_id("alpha")], weights[term_id("beta")]
    assert alpha > beta            # higher tf → higher weight...
    assert alpha < 4 * beta        # ...but saturating, not linear
    q_idx, q_vals = bm25_query_vector("alpha beta beta")
    assert len(q_idx) == 2 and set(q_vals) == {1.0}


def test_bm25_empty_text():
    assert bm25_doc_vector("the and of") == ([], [])
    assert bm25_query_vector("") == ([], [])


# ── Hybrid vs dense on a rare identifier (REAL MiniLM model) ──────────────────

CORPUS = {
    "warranty1": "Our standard warranty covers replacement parts for two years after purchase, including shipping of the replacement part.",
    "warranty2": "To claim warranty on a part, contact support with your order number; replacement parts ship within five business days.",
    "warranty3": "Extended warranty plans add a third year of coverage for parts and labour on all hardware products.",
    "warranty4": "Warranty does not cover parts damaged by misuse, water exposure or unauthorised repair.",
    "target":    "Gasket kit QX-7781 ships in a blue cardboard box with twelve rubber rings and an instruction leaflet.",
    "other1":    "The cafeteria serves vegetarian lunch on Tuesdays and Thursdays.",
    "other2":    "Quarterly planning meetings are held in the large conference room on floor three.",
}


@pytest.fixture
def real_minilm():
    rag_service.set_embedder(rag_service.MiniLMEmbeddings())


def test_hybrid_finds_rare_keyword_that_dense_misses(real_minilm):
    for doc_id, text in CORPUS.items():
        rag_service.index_documents([Document(page_content=text)], "tenant-x", doc_id, doc_id,
                                    "text", chunk=False)
    q = "What is the warranty on part QX-7781?"
    top = lambda mode: [h.payload["file_id"] for h in rag_service.search("tenant-x", q, limit=3, mode=mode)]  # noqa: E731

    assert "target" not in top("dense")       # semantics pull toward the "warranty" docs
    assert top("bm25")[0] == "target"          # the rare code is a strong lexical signal
    assert "target" in top("hybrid")           # RRF keeps both signals


def test_hybrid_search_reports_which_retrievers_matched():
    rag_service.index_documents([Document(page_content="zebra crossing rules")], "t", "f1", "f1", "text", chunk=False)
    rag_service.index_documents([Document(page_content="unrelated note")], "t", "f2", "f2", "text", chunk=False)
    hits = rag_service.search("t", "zebra", limit=2, mode="hybrid")
    assert hits[0].payload["file_id"] == "f1"
    assert set(hits[0].sources) == {"dense", "bm25"}


def test_reranker_reorders_candidates():
    for i, text in enumerate(["apples are red", "bananas are yellow", "cherries are dark red"]):
        rag_service.index_documents([Document(page_content=text)], "t", f"f{i}", f"f{i}", "text", chunk=False)

    class FakeCrossEncoder:
        def predict(self, pairs, **kwargs):
            return [1.0 if "bananas" in doc else 0.0 for _, doc in pairs]

    rag_service.set_reranker(FakeCrossEncoder())
    docs = rag_service.retrieve("red fruit", tenant_id="t", top_k=1, use_reranker=True)
    assert docs[0].page_content == "bananas are yellow"
    assert docs[0].metadata["rerank_score"] == 1.0


def test_chunking_is_token_bounded_and_sentence_aware():
    sentence = "The quarterly revenue of the northern division grew steadily this year. "
    docs = rag_service.chunk_documents([Document(page_content=sentence * 80)], "text")
    assert len(docs) > 1
    tok = rag_service.get_text_splitter()._length_function
    from config import CHUNK_TOKENS
    for d in docs:
        assert tok(d.page_content) <= CHUNK_TOKENS
        assert d.page_content.rstrip().endswith(".")   # split on sentence boundaries
