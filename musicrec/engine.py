"""One entry point over the tag model, the play-count model, and the shelves."""

import numpy as np
import pandas as pd

from musicrec.content import TagProfile
from musicrec.factorize import ImplicitSVD
from musicrec.hybrid import diversify, fuse, rank_fused
from musicrec.rank import top_ids
from musicrec.rules import Shelves


class MusicRecommender:
    def __init__(self, n_components: int = 32, seed: int = 22, svd_weight: float = 0.7):
        self.n_components = n_components
        self.seed = seed
        self.svd_weight = svd_weight
        self.names: dict[int, str] = {}
        self.seen: dict[int, set[int]] = {}
        self.artist_ids = np.array([], dtype=np.int64)
        self.svd = ImplicitSVD(n_components=n_components, seed=seed)
        self.tags = TagProfile()
        self.shelves = Shelves()

    def fit(self, plays: pd.DataFrame, artists: pd.DataFrame, tagged: pd.DataFrame, tags: pd.DataFrame, friends: pd.DataFrame):
        self.names = dict(zip(artists["artist_id"].astype(int), artists["name"].astype(str)))
        self.seen = {}
        for user_id, artist_id in zip(plays["user_id"].to_numpy(), plays["artist_id"].to_numpy()):
            self.seen.setdefault(int(user_id), set()).add(int(artist_id))

        self.artist_ids = np.array(sorted(plays["artist_id"].unique()), dtype=np.int64)
        self.svd.fit(plays, self.artist_ids)
        self.tags.fit(plays, tagged, tags, self.artist_ids)
        self.shelves.fit(plays, friends)
        return self

    def name(self, artist_id: int) -> str:
        return self.names.get(int(artist_id), f"artist {artist_id}")

    def recommend(self, user_id: int, k: int = 10, method: str = "hybrid") -> list[int]:
        user_id = int(user_id)
        seen = self.seen.get(user_id, set())
        if method == "popular":
            return self.shelves.popular(k, seen)
        if method == "friends":
            artists, _fallback = self.shelves.friends_listening(user_id, k, seen)
            return artists
        if method == "svd":
            return self._from_scores(self.svd.score_user(user_id), k, seen)
        if method == "content":
            return self._from_scores(self.tags.score_user(user_id), k, seen)
        if method == "hybrid":
            return self._hybrid(user_id, k, diverse=False)
        if method == "hybrid_diverse":
            return self._hybrid(user_id, k, diverse=True)
        raise ValueError(f"Unknown method: {method}")

    def also_played(self, artist_id: int, k: int = 10) -> list[int]:
        return self.shelves.also_played(int(artist_id), k, exclude={int(artist_id)})

    def _from_scores(self, scores: np.ndarray | None, k: int, seen: set[int]) -> list[int]:
        if scores is None:
            return self.shelves.popular(k, seen)
        return top_ids(scores, self.artist_ids, k, seen)

    def _hybrid(self, user_id: int, k: int, diverse: bool) -> list[int]:
        seen = self.seen.get(user_id, set())
        blended = fuse(
            self.svd.score_user(user_id),
            self.tags.score_user(user_id),
            svd_weight=self.svd_weight,
        )
        if blended is None:
            return self.shelves.popular(k, seen)
        if not diverse:
            return top_ids(blended, self.artist_ids, k, seen)
        pool = rank_fused(blended, self.artist_ids, k, seen, pool=max(80, k))
        return diversify(pool, self.tags.primary_tag, k, max_per_tag=2)
