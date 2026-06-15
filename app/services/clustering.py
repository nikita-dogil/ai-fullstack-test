"""News clustering (Part 2a).

Groups news by key attributes (company, location, industry) and, within an
attribute group, merges articles that describe the *same event* using textual
similarity. Two-level design:

  Level 1 — blocking by attribute key
      Articles are partitioned by a coarse key (company first, then industry,
      else location). This is the standard "blocking" trick: it makes the
      O(n²) similarity step scale, because we only compare articles that already
      share an attribute instead of all pairs globally.

  Level 2 — similarity merge inside a block
      Within each block we build TF-IDF vectors over lemmatized tokens and link
      any pair with cosine similarity ≥ threshold. Transitive links are resolved
      with a union-find structure, so a chain A~B~C collapses into one cluster
      even if A and C are not directly similar.

TF-IDF + cosine + union-find are implemented from scratch (numpy only) to make
the algorithm explicit and dependency-light rather than hiding it behind a
library call.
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


# ── union-find ──────────────────────────────────────────────────────────────
class _UnionFind:
    def __init__(self, n: int) -> None:
        self._parent = list(range(n))

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]  # path compression
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


# ── TF-IDF (from scratch) ───────────────────────────────────────────────────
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

    # Smoothed idf, standard form.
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


# ── public API ──────────────────────────────────────────────────────────────
def cluster_documents(
    docs: list[Document],
    *,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[Cluster]:
    """Cluster documents by attributes + intra-block textual similarity."""
    for doc in docs:
        if not doc.tokens:
            doc.tokens = lemmas(doc.text)

    # IDF is computed over the WHOLE corpus (not per-block): in a 2-document
    # block the document frequency of shared terms would be 2, giving them the
    # lowest idf and destroying exactly the similarity we want to detect. Global
    # idf keeps distinctive shared terms informative.
    matrix = _tfidf_matrix([d.tokens for d in docs])
    row_of = {id(doc): i for i, doc in enumerate(docs)}

    # Level 1: block by attribute key.
    blocks: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        blocks[_block_key(doc.attributes)].append(doc)

    clusters: list[Cluster] = []
    for block_docs in blocks.values():
        clusters.extend(_cluster_block(block_docs, matrix, row_of, threshold))

    # Largest, then most negative first — surfaces the loudest stories.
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
    # Cosine similarity = dot product of L2-normalized (global TF-IDF) rows.
    sim = sub @ sub.T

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
