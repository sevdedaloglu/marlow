"""Offline check: hide part of each listener's history, then see what comes back.

The split is random and fixed by a seed. It is not a time split, because the
play table has no timestamps. Popularity, friends, tags, SVD, and the blend
are all scored on the same hidden artists.
"""

import numpy as np
import pandas as pd

from musicrec.engine import MusicRecommender
from musicrec.hybrid import diversify, fuse, rank_fused
from musicrec.rank import top_ids


def holdout_split(plays: pd.DataFrame, min_items: int = 12, test_frac: float = 0.2, seed: int = 22):
    rng = np.random.default_rng(seed)
    train_frames = []
    hidden: list[tuple[int, set[int]]] = []
    for user_id, group in plays.groupby("user_id"):
        artist_ids = group["artist_id"].to_numpy()
        if len(artist_ids) < min_items:
            train_frames.append(group)
            continue
        n_test = max(1, int(round(len(artist_ids) * test_frac)))
        n_test = min(n_test, len(artist_ids) - 5)
        chosen = set(int(artist) for artist in rng.choice(artist_ids, size=n_test, replace=False))
        hidden.append((int(user_id), chosen))
        train_frames.append(group[~group["artist_id"].isin(chosen)])
    train = pd.concat(train_frames, ignore_index=True)
    return train, hidden


def _ids_or_chart(model: MusicRecommender, scores, k: int, seen: set[int]) -> list[int]:
    if scores is None:
        return model.shelves.popular(k, seen)
    return top_ids(np.asarray(scores), model.artist_ids, k, seen)


def _ndcg(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for rank, artist_id in enumerate(recommended[:k], start=1):
        if artist_id in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(k, len(relevant))
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def evaluate(tables: dict[str, pd.DataFrame], k: int = 10) -> list[dict]:
    train, hidden = holdout_split(tables["plays"])
    model = MusicRecommender().fit(
        train,
        tables["artists"],
        tables["tagged"],
        tables["tags"],
        tables["friends"],
    )
    methods = ["popular", "friends", "content", "svd", "hybrid", "hybrid_diverse"]
    buckets = {
        name: {"precision": [], "recall": [], "ndcg": [], "artists": set()}
        for name in methods
    }
    user_ids = [user_id for user_id, _relevant in hidden]
    svd_matrix = model.svd.user_factors @ model.svd.item_factors.T
    content_matrix = model.tags.score_many(user_ids)
    friend_fallbacks = 0
    for row_index, (user_id, relevant) in enumerate(hidden):
        seen = model.seen.get(user_id, set())
        lists = {
            "popular": model.shelves.popular(k, seen),
        }
        friend_list, fell_back = model.shelves.friends_listening(user_id, k, seen)
        lists["friends"] = friend_list
        if fell_back:
            friend_fallbacks += 1
        svd_row = None
        svd_index = model.svd.user_pos.get(user_id)
        if svd_index is not None:
            svd_row = np.asarray(svd_matrix[svd_index])
        content_row = np.asarray(content_matrix[row_index])
        if not np.any(np.abs(content_row) > 1e-8):
            content_row = None
        lists["svd"] = _ids_or_chart(model, svd_row, k, seen)
        lists["content"] = _ids_or_chart(model, content_row, k, seen)
        blended = fuse(svd_row, content_row, svd_weight=model.svd_weight)
        lists["hybrid"] = _ids_or_chart(model, blended, k, seen)
        if blended is None:
            lists["hybrid_diverse"] = model.shelves.popular(k, seen)
        else:
            pool = rank_fused(blended, model.artist_ids, k, seen, pool=max(80, k))
            lists["hybrid_diverse"] = diversify(pool, model.tags.primary_tag, k, max_per_tag=2)
        for name in methods:
            recommended = lists[name]
            hits = sum(1 for artist_id in recommended if artist_id in relevant)
            buckets[name]["precision"].append(hits / k)
            buckets[name]["recall"].append(hits / len(relevant))
            buckets[name]["ndcg"].append(_ndcg(recommended, relevant, k))
            buckets[name]["artists"].update(recommended)

    catalog = len(model.artist_ids)
    rows = []
    for name in methods:
        bucket = buckets[name]
        rows.append(
            {
                "method": name,
                "users": len(hidden),
                "precision_at_10": float(np.mean(bucket["precision"])),
                "recall_at_10": float(np.mean(bucket["recall"])),
                "ndcg_at_10": float(np.mean(bucket["ndcg"])),
                "coverage": len(bucket["artists"]) / catalog if catalog else 0.0,
                "friend_fallbacks": friend_fallbacks if name == "friends" else None,
                "svd_variance_captured": model.svd.explained_variance_ratio,
                "tag_vocabulary": model.tags.vocabulary_size,
            }
        )
    return rows
