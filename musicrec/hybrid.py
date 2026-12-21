"""Blend factorization scores with the tag profile, then optionally spread tags."""

import numpy as np

from musicrec.rank import top_ids


def _unit_interval(scores: np.ndarray) -> np.ndarray:
    finite = np.isfinite(scores)
    scaled = np.zeros(scores.shape, dtype=np.float64)
    if not finite.any():
        return scaled
    low = float(scores[finite].min())
    high = float(scores[finite].max())
    if high - low < 1e-9:
        scaled[finite] = 1.0
        return scaled
    scaled[finite] = (scores[finite] - low) / (high - low)
    return scaled


def fuse(svd_scores: np.ndarray | None, content_scores: np.ndarray | None, svd_weight: float = 0.7) -> np.ndarray | None:
    if svd_scores is None and content_scores is None:
        return None
    if svd_scores is None:
        return content_scores
    if content_scores is None:
        return svd_scores
    return svd_weight * _unit_interval(svd_scores) + (1.0 - svd_weight) * _unit_interval(content_scores)


def diversify(ranked: list[int], primary_tag: dict[int, str], k: int, max_per_tag: int = 2) -> list[int]:
    """Keep a strong order, but do not let one tag fill the whole shelf."""
    chosen: list[int] = []
    deferred: list[int] = []
    used: dict[str, int] = {}
    for artist_id in ranked:
        tag = primary_tag.get(artist_id)
        if tag is not None and used.get(tag, 0) >= max_per_tag:
            deferred.append(artist_id)
            continue
        chosen.append(artist_id)
        if tag is not None:
            used[tag] = used.get(tag, 0) + 1
        if len(chosen) == k:
            return chosen
    for artist_id in deferred:
        if artist_id not in chosen:
            chosen.append(artist_id)
        if len(chosen) == k:
            break
    return chosen


def rank_fused(scores: np.ndarray, artist_ids: np.ndarray, k: int, exclude: set[int], pool: int = 80) -> list[int]:
    return top_ids(scores, artist_ids, max(k, pool), exclude)
