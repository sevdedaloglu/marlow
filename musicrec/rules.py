"""Shelves that do not need a learned model.

These exist so a brand-new listener, or a listener with no friend links,
still gets a list. They are also the comparison point for the learned models.
"""

from collections import defaultdict

import numpy as np
import pandas as pd


class Shelves:
    def fit(self, plays: pd.DataFrame, friends: pd.DataFrame):
        self.listener_count: dict[int, int] = {}
        self.user_artists: dict[int, list[tuple[int, float]]] = defaultdict(list)
        listeners: dict[int, list[int]] = defaultdict(list)

        for user_id, artist_id, weight in zip(
            plays["user_id"].to_numpy(),
            plays["artist_id"].to_numpy(),
            plays["weight"].to_numpy(),
        ):
            user_id = int(user_id)
            artist_id = int(artist_id)
            weight = float(weight)
            self.user_artists[user_id].append((artist_id, weight))
            listeners[artist_id].append(user_id)

        medians = plays.groupby("artist_id")["weight"].median()
        counts = plays.groupby("artist_id")["user_id"].nunique()
        scored = []
        for artist_id, n_listeners in counts.items():
            artist_id = int(artist_id)
            self.listener_count[artist_id] = int(n_listeners)
            score = float(n_listeners) * np.log1p(float(medians.loc[artist_id]))
            scored.append((score, artist_id))
        scored.sort(reverse=True)
        self.popular_order = [artist_id for _, artist_id in scored]

        self.friends: dict[int, list[int]] = defaultdict(list)
        for user_id, friend_id in zip(friends["user_id"].to_numpy(), friends["friend_id"].to_numpy()):
            self.friends[int(user_id)].append(int(friend_id))

        self._listeners = listeners
        return self

    def popular(self, k: int, exclude: set[int]) -> list[int]:
        chosen = []
        for artist_id in self.popular_order:
            if artist_id in exclude:
                continue
            chosen.append(artist_id)
            if len(chosen) == k:
                break
        return chosen

    def friends_listening(self, user_id: int, k: int, exclude: set[int]) -> tuple[list[int], bool]:
        """Return (artist ids, used_fallback). Fallback is the global chart."""
        totals: dict[int, float] = defaultdict(float)
        linked = 0
        for friend_id in self.friends.get(int(user_id), []):
            plays = self.user_artists.get(friend_id)
            if not plays:
                continue
            linked += 1
            for artist_id, weight in plays:
                if artist_id in exclude:
                    continue
                totals[artist_id] += np.log1p(weight)
        if linked == 0 or not totals:
            return self.popular(k, exclude), True
        ranked = sorted(totals, key=totals.get, reverse=True)
        return ranked[:k], False

    def also_played(self, artist_id: int, k: int, exclude: set[int] | None = None) -> list[int]:
        """Artists often played by the same people, damped by how famous they are."""
        exclude = exclude or set()
        seed_listeners = self._listeners.get(int(artist_id), [])
        if not seed_listeners:
            return []
        shared: dict[int, int] = defaultdict(int)
        for user_id in seed_listeners:
            for other_id, _weight in self.user_artists.get(user_id, []):
                if other_id == artist_id or other_id in exclude:
                    continue
                shared[other_id] += 1
        # One listener in common is just that person's history, not a pattern.
        ranked = sorted(
            (other for other, count in shared.items() if count >= 3),
            key=lambda other: shared[other] / np.log1p(self.listener_count.get(other, 1)),
            reverse=True,
        )
        return ranked[:k]
