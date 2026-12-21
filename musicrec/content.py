"""Content model: each artist is a bag of listener tags.

Play counts never enter the item vectors. A listener is represented as the
play-weighted average of artists they already played, then compared to every
artist with cosine similarity.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Tags that describe the listener's habit, not the music.
TAG_STOP = {
    "seen live",
    "favorites",
    "favorite",
    "favourites",
    "favourite",
    "awesome",
    "amazing",
    "beautiful",
    "cool",
    "love",
    "loved",
    "best",
    "good",
    "nice",
    "fun",
    "epic",
    "catchy",
    "sexy",
    "cute",
    "perfect",
    "my favorite",
    "heard on pandora",
    "under 2000 listeners",
    "check out",
}


def _token(tag: str) -> str:
    cleaned = " ".join(tag.lower().replace("-", " ").split())
    if cleaned in TAG_STOP or len(cleaned) < 2:
        return ""
    return cleaned.replace(" ", "_")


class TagProfile:
    def __init__(self):
        self.artist_ids = np.array([], dtype=np.int64)
        self.pos: dict[int, int] = {}
        self.matrix = None
        self.user_weights: dict[int, dict[int, float]] = {}
        self.primary_tag: dict[int, str] = {}

    def fit(self, plays: pd.DataFrame, tagged: pd.DataFrame, tags: pd.DataFrame, artist_ids: np.ndarray):
        self.artist_ids = np.asarray(artist_ids, dtype=np.int64)
        self.pos = {int(artist): index for index, artist in enumerate(self.artist_ids)}

        self.user_weights = {}
        for user_id, artist_id, weight in zip(
            plays["user_id"].to_numpy(),
            plays["artist_id"].to_numpy(),
            plays["weight"].to_numpy(),
        ):
            self.user_weights.setdefault(int(user_id), {})[int(artist_id)] = float(weight)

        names = dict(zip(tags["tag_id"].astype(int), tags["tag"].astype(str)))
        counts = tagged.groupby(["artist_id", "tag_id"]).size().reset_index(name="n")

        bags: dict[int, list[tuple[str, int]]] = {}
        best: dict[int, tuple[int, str]] = {}
        for artist_id, tag_id, n in zip(counts["artist_id"], counts["tag_id"], counts["n"]):
            token = _token(names.get(int(tag_id), ""))
            if not token:
                continue
            artist_id = int(artist_id)
            n = int(n)
            bags.setdefault(artist_id, []).append((token, n))
            current = best.get(artist_id)
            if current is None or n > current[0] or (n == current[0] and token < current[1]):
                best[artist_id] = (n, token)
        self.primary_tag = {artist: tag for artist, (_, tag) in best.items()}

        documents = []
        for artist_id in self.artist_ids:
            parts = []
            for token, n in bags.get(int(artist_id), []):
                parts.extend([token] * min(n, 3))
            documents.append(" ".join(parts))

        vectorizer = TfidfVectorizer(token_pattern=r"[a-z0-9_]+", min_df=2)
        self.matrix = vectorizer.fit_transform(documents)
        self.vocabulary_size = len(vectorizer.vocabulary_)
        return self

    def score_user(self, user_id: int) -> np.ndarray | None:
        weights = self.user_weights.get(int(user_id))
        if not weights or self.matrix is None:
            return None
        indexes = []
        values = []
        for artist_id, weight in weights.items():
            index = self.pos.get(artist_id)
            if index is None:
                continue
            indexes.append(index)
            values.append(np.log1p(weight))
        if not indexes:
            return None
        values = np.asarray(values, dtype=np.float64)
        values /= values.sum()
        profile = np.asarray(self.matrix[indexes].T.dot(values)).ravel()
        norm = np.linalg.norm(profile)
        if norm < 1e-9:
            return None
        profile /= norm
        return np.asarray(self.matrix.dot(profile)).ravel()

    def score_many(self, user_ids: list[int]) -> np.ndarray:
        """One matrix product for many listeners. Rows match `user_ids`."""
        width = self.matrix.shape[1]
        profiles = np.zeros((len(user_ids), width), dtype=np.float32)
        for row, user_id in enumerate(user_ids):
            weights = self.user_weights.get(int(user_id))
            if not weights:
                continue
            indexes = []
            values = []
            for artist_id, weight in weights.items():
                index = self.pos.get(artist_id)
                if index is None:
                    continue
                indexes.append(index)
                values.append(np.log1p(weight))
            if not indexes:
                continue
            values = np.asarray(values, dtype=np.float32)
            values /= values.sum()
            profile = np.asarray(self.matrix[indexes].T.dot(values)).ravel()
            norm = np.linalg.norm(profile)
            if norm < 1e-9:
                continue
            profiles[row] = profile / norm
        return np.asarray(self.matrix.dot(profiles.T).T)
