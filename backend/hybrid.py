"""
hybrid.py — Lexical (BM25) sparse vectors and Reciprocal Rank Fusion.

"Hybrid" in Vexigent means: dense MiniLM similarity + BM25 lexical match,
fused with RRF. This module holds the pure-Python half of that:

  * tokenize()            lowercase word tokens, stop-words dropped, light stemming
  * bm25_doc_vector()     hashed term ids → BM25 term-frequency weights
  * bm25_query_vector()   hashed term ids → 1.0 (Qdrant applies IDF server-side
                          through the sparse vector's `Modifier.IDF`)
  * rrf_fuse()            Reciprocal Rank Fusion of any number of ranked lists

Hashing terms (instead of keeping a vocabulary) keeps indexing stateless, so
documents can be added by any process without a shared vocabulary file.
"""

import re
import zlib
from collections import Counter
from typing import Dict, Hashable, Iterable, List, Sequence, Tuple

try:
    import snowballstemmer
    _STEMMER = snowballstemmer.stemmer("english")
except Exception:  # optional dependency
    _STEMMER = None

# BM25 parameters. Qdrant computes the IDF part; we supply the TF part.
BM25_K1 = 1.2
BM25_B = 0.75
BM25_AVG_DOC_LEN = 120.0  # tokens; close to the average chunk length after stop-words

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its
itself just me more most my myself no nor not now of off on once only or other our ours
ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours yourself yourselves
""".split())


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens with stop-words removed and stemming applied."""
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
    if _STEMMER is not None:
        tokens = _STEMMER.stemWords(tokens)
    return tokens


def term_id(token: str) -> int:
    """Stable 31-bit hash of a token (Qdrant sparse indices are uint32)."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _merge(pairs: Iterable[Tuple[int, float]]) -> Tuple[List[int], List[float]]:
    # Hash collisions are rare but must not produce duplicate indices.
    merged: Dict[int, float] = {}
    for idx, val in pairs:
        merged[idx] = merged.get(idx, 0.0) + val
    indices = sorted(merged)
    return indices, [merged[i] for i in indices]


def bm25_doc_vector(text: str) -> Tuple[List[int], List[float]]:
    """BM25 term-frequency weights for a document chunk."""
    tokens = tokenize(text)
    if not tokens:
        return [], []
    doc_len = len(tokens)
    norm = BM25_K1 * (1 - BM25_B + BM25_B * doc_len / BM25_AVG_DOC_LEN)
    counts = Counter(tokens)
    return _merge(
        (term_id(tok), tf * (BM25_K1 + 1) / (tf + norm)) for tok, tf in counts.items()
    )


def bm25_query_vector(text: str) -> Tuple[List[int], List[float]]:
    """Query-side vector: each distinct term weighted 1.0 (IDF applied by Qdrant)."""
    return _merge((term_id(tok), 1.0) for tok in set(tokenize(text)))


def rrf_fuse(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> List[Tuple[Hashable, float]]:
    """
    Reciprocal Rank Fusion.

    score(d) = Σ_lists 1 / (k + rank_d), rank starting at 1.
    Returns (id, score) sorted by score desc; ties keep first-seen order.
    """
    scores: Dict[Hashable, float] = {}
    order: Dict[Hashable, int] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id not in order:
                order[doc_id] = len(order)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))
