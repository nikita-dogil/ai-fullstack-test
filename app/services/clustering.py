"""News clustering (Part 2a).

Two-level design:
  1. Blocking by attribute key (company → industry → location) to keep the
     pairwise similarity step scalable.
  2. TF-IDF + cosine similarity inside each block, with union-find to merge
     transitive chains (A~B~C → one cluster).

TF-IDF, cosine and union-find are implemented from scratch (numpy only).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from app.schemas.news import Attributes, SentimentResult
from app.services.text import lemmas

DEFAULT_SIMILARITY_THRESHOLD = 0.35


@dataclass
class Document:
    """One article carried through the pipeline with its derived data."""

    index: int
    title: str
    body: str
    attributes: Attributes
    sentiment: SentimentResult
    tokens: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.title} {self.body}".strip()


@dataclass
class Cluster:
    members: list[Document]

    @property
    def size(self) -> int:
        return len(self.members)

    def key_attributes(self) -> Attributes:
        """Pick the dominant attribute values across the cluster (majority vote)."""
        return Attributes(
            company=_majority(d.attributes.company for d in self.members),
            location=_majority(d.attributes.location for d in self.members),
            industry=_majority(d.attributes.industry for d in self.members),
        )

    @property
    def avg_sentiment(self) -> float:
        scores = [d.sentiment.score for d in self.members]
        return round(sum(scores) / len(scores), 4) if scores else 0.0


class _UnionFind:
    def __init__(self, n: int) -> None:
        self._parent = list(range(n))

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


def _tfidf_matrix(token_lists: list[list[str]]) -> np.ndarray:
    """Return an L2-normalized TF-IDF matrix (rows = documents)."""
    vocab: dict[str, int] = {}
    for tokens in token_lists:
        for tok in tokens:
            vocab.setdefault(tok, len(vocab))

    n_docs, n_terms = len(token_lists), len(vocab)
    if n_terms == 0:
        return np.zeros((n_docs, 0))

    tf = np.zeros((n_docs, n_terms))
    df = np.zeros(n_terms)
    for row, tokens in enumerate(token_lists):
        if not tokens:
            continue
        counts: dict[int, int] = defaultdict(int)
        for tok in tokens:
            counts[vocab[tok]] += 1
        for col, cnt in counts.items():
            tf[row, col] = cnt / len(tokens)
            df[col] += 1

    idf = np.log((1 + n_docs) / (1 + df)) + 1.0
    matrix = tf * idf

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _majority(values) -> str | None:
    counts: dict[str, int] = defaultdict(int)
    for v in values:
        if v:
            counts[v] += 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def _block_key(attrs: Attributes) -> str:
    """Coarse blocking key. Company is most discriminative; fall back gracefully."""
    return attrs.company or attrs.industry or attrs.location or "__unattributed__"


def cluster_documents(
    docs: list[Document],
    *,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[Cluster]:
    """Cluster documents by attributes + intra-block textual similarity."""
    for doc in docs:
        if not doc.tokens:
            doc.tokens = lemmas(doc.text)

    # IDF over the whole corpus, not per-block: in a 2-doc block shared terms
    # would get df=2 and the lowest idf, destroying the similarity we look for.
    matrix = _tfidf_matrix([d.tokens for d in docs])
    row_of = {id(doc): i for i, doc in enumerate(docs)}

    blocks: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        blocks[_block_key(doc.attributes)].append(doc)

    clusters: list[Cluster] = []
    for block_docs in blocks.values():
        clusters.extend(_cluster_block(block_docs, matrix, row_of, threshold))

    clusters.sort(key=lambda c: (len(c.members), -c.avg_sentiment), reverse=True)
    return clusters


def _cluster_block(
    block_docs: list[Document],
    matrix: np.ndarray,
    row_of: dict[int, int],
    threshold: float,
) -> list[Cluster]:
    n = len(block_docs)
    if n == 1:
        return [Cluster(members=list(block_docs))]

    rows = [row_of[id(d)] for d in block_docs]
    sub = matrix[rows]
    sim = sub @ sub.T  # cosine: dot product of L2-normalized rows

    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                uf.union(i, j)

    grouped: dict[int, list[Document]] = defaultdict(list)
    for idx, doc in enumerate(block_docs):
        grouped[uf.find(idx)].append(doc)

    return [Cluster(members=members) for members in grouped.values()]


def cosine_similarity(a_tokens: list[str], b_tokens: list[str]) -> float:
    """Convenience helper used by tests / ad-hoc comparisons."""
    matrix = _tfidf_matrix([a_tokens, b_tokens])
    if matrix.shape[1] == 0:
        return 0.0
    return float(matrix[0] @ matrix[1])
