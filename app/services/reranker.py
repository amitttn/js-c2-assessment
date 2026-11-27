"""Hybrid reranker: orders candidates by vector, keyword, and heading evidence.

Architectural boundary: pure scoring with no I/O and no access control. Callers must pass
only candidates the requester is already authorized to see. The reranker never sees
restricted text it could leak, because retrieval filters by scope before it gets here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# WHY: fixed, documented weights (see README). The FAISS cosine is the main signal. Keyword
# overlap rescues exact terms the embedding can blur, such as numbers and names ("Band C",
# "60 USD"). The heading bonus favours sections whose title names the topic, which is the
# usual citation target. The weights sum to 1.0, so the score stays in [0, 1].
W_COSINE: float = 0.60
W_KEYWORD: float = 0.25
W_HEADING: float = 0.15

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# WHY: a small stopword list keeps "what", "how", "the" from matching every chunk.
# Numbers and single letters are kept on purpose ("5", "60", "c").
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
        "how", "i", "in", "is", "it", "its", "many", "me", "my", "of", "on", "or", "our",
        "the", "there", "this", "to", "we", "what", "when", "which", "who", "with", "you",
        "your",
    }
)


@dataclass(frozen=True)
class RerankCandidate:
    """One authorized chunk competing for a place in the results.

    Attributes:
        key: Stable tie-break key (the chunk ID).
        cosine: FAISS inner product on normalized vectors (cosine similarity).
        text: Stored chunk text (unprefixed).
        heading: Full section heading path, e.g. ``Leave Policy > Annual Leave``.
    """

    key: str
    cosine: float
    text: str
    heading: str


@dataclass(frozen=True)
class ScoredCandidate:
    """A candidate with its hybrid score.

    Attributes:
        candidate: The scored candidate.
        score: Hybrid score in ``[0, 1]``. Higher is better.
    """

    candidate: RerankCandidate
    score: float


def tokenize(text: str) -> frozenset[str]:
    """Split text into lowercase alphanumeric tokens without stopwords.

    Args:
        text: Any text (query, chunk, or heading).

    Returns:
        The set of content tokens.
    """
    return frozenset(tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS)


def overlap_ratio(query_tokens: frozenset[str], target_tokens: frozenset[str]) -> float:
    """Return the share of query tokens present in the target.

    WHY: dividing by the query size means a long query cannot score higher than a short
    one just because it has more words. A query with no content tokens scores 0.

    Args:
        query_tokens: Content tokens of the query.
        target_tokens: Content tokens of the candidate text.

    Returns:
        A value in ``[0, 1]``.
    """
    if not query_tokens:
        return 0.0
    return len(query_tokens & target_tokens) / len(query_tokens)


def score_candidate(query_tokens: frozenset[str], candidate: RerankCandidate) -> float:
    """Compute the weighted hybrid score for one candidate.

    WHY: the cosine is clamped to ``[0, 1]``. A negative similarity means "unrelated", and
    letting it subtract from the score would rank unrelated chunks below empty ones.

    Args:
        query_tokens: Content tokens of the query.
        candidate: Candidate to score.

    Returns:
        The hybrid score in ``[0, 1]``.
    """
    cosine = min(1.0, max(0.0, candidate.cosine))
    keyword = overlap_ratio(query_tokens, tokenize(candidate.text))
    heading = overlap_ratio(query_tokens, tokenize(candidate.heading))
    return W_COSINE * cosine + W_KEYWORD * keyword + W_HEADING * heading


def rerank(query: str, candidates: Iterable[RerankCandidate]) -> list[ScoredCandidate]:
    """Score and sort candidates, best first.

    WHY: ties are broken by `key`, so the same query over the same index always returns the
    same order, which keeps tests and evaluation reproducible.

    Args:
        query: The user's search text.
        candidates: Authorized candidates from the retrieval layer.

    Returns:
        Candidates sorted by descending score, then ascending key.
    """
    query_tokens = tokenize(query)
    scored = [ScoredCandidate(candidate=c, score=score_candidate(query_tokens, c)) for c in candidates]
    scored.sort(key=lambda item: (-item.score, item.candidate.key))
    return scored
