"""Turn a score vector into a short list of artist ids."""

import numpy as np


def top_ids(scores: np.ndarray, artist_ids: np.ndarray, k: int, exclude: set[int]) -> list[int]:
    if k <= 0 or len(artist_ids) == 0:
        return []
    usable = scores.copy()
    if exclude:
        exclude_arr = np.fromiter(exclude, dtype=np.int64, count=len(exclude))
        positions = {int(artist): index for index, artist in enumerate(artist_ids)}
        for artist in exclude_arr:
            index = positions.get(int(artist))
            if index is not None:
                usable[index] = -np.inf
    finite = np.isfinite(usable)
    available = int(finite.sum())
    if available == 0:
        return []
    take = min(k, available)
    # argpartition needs a real kth index; skip it when the list is tiny.
    if take == available:
        order = np.argsort(usable)[::-1][:take]
    else:
        picked = np.argpartition(usable, -take)[-take:]
        order = picked[np.argsort(usable[picked])[::-1]]
    return [int(artist_ids[index]) for index in order]
