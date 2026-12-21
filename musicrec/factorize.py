"""Collaborative model for implicit plays.

Last.fm stores how often someone played an artist, not a 1–5 star rating.
Those counts are log-compressed and factored with truncated SVD. The score
for a listener is the dot product of their factors and an artist's factors.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


class ImplicitSVD:
    def __init__(self, n_components: int = 32, seed: int = 22):
        self.n_components = n_components
        self.seed = seed
        self.artist_ids = np.array([], dtype=np.int64)
        self.user_ids = np.array([], dtype=np.int64)
        self.user_pos: dict[int, int] = {}
        self.user_factors = None
        self.item_factors = None
        self.explained_variance_ratio = 0.0

    def fit(self, plays: pd.DataFrame, artist_ids: np.ndarray):
        self.artist_ids = np.asarray(artist_ids, dtype=np.int64)
        artist_pos = {int(artist): index for index, artist in enumerate(self.artist_ids)}
        self.user_ids = np.array(sorted(plays["user_id"].unique()), dtype=np.int64)
        self.user_pos = {int(user): index for index, user in enumerate(self.user_ids)}

        rows = []
        cols = []
        data = []
        for user_id, artist_id, weight in zip(
            plays["user_id"].to_numpy(),
            plays["artist_id"].to_numpy(),
            plays["weight"].to_numpy(),
        ):
            column = artist_pos.get(int(artist_id))
            if column is None:
                continue
            rows.append(self.user_pos[int(user_id)])
            cols.append(column)
            data.append(np.log1p(float(weight)))

        matrix = sparse.csr_matrix(
            (np.asarray(data, dtype=np.float32), (rows, cols)),
            shape=(len(self.user_ids), len(self.artist_ids)),
        )
        components = min(self.n_components, min(matrix.shape) - 1)
        svd = TruncatedSVD(n_components=components, random_state=self.seed)
        self.user_factors = svd.fit_transform(matrix).astype(np.float32)
        self.item_factors = svd.components_.T.astype(np.float32)
        self.explained_variance_ratio = float(svd.explained_variance_ratio_.sum())
        return self

    def score_user(self, user_id: int) -> np.ndarray | None:
        index = self.user_pos.get(int(user_id))
        if index is None or self.user_factors is None:
            return None
        return self.user_factors[index] @ self.item_factors.T
