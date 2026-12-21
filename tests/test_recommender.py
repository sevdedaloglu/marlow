import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from musicrec.dataset import load_tables
from musicrec.engine import MusicRecommender
from musicrec.evaluate import holdout_split


class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = load_tables()
        cls.model = MusicRecommender().fit(
            cls.tables["plays"],
            cls.tables["artists"],
            cls.tables["tagged"],
            cls.tables["tags"],
            cls.tables["friends"],
        )

    def test_tables_are_populated(self):
        self.assertGreater(len(self.tables["plays"]), 1000)
        self.assertGreater(self.tables["artists"]["artist_id"].nunique(), 1000)

    def test_personalized_lists_skip_artists_already_played(self):
        user_id = next(iter(self.model.seen))
        seen = self.model.seen[user_id]
        for method in ("content", "svd", "hybrid", "popular"):
            recommended = self.model.recommend(user_id, k=10, method=method)
            self.assertTrue(recommended)
            self.assertTrue(set(recommended).isdisjoint(seen), method)

    def test_unknown_listener_gets_the_chart(self):
        chart = self.model.recommend(999_999_999, k=5, method="hybrid")
        popular = self.model.recommend(999_999_999, k=5, method="popular")
        self.assertEqual(chart, popular)

    def test_holdout_does_not_overlap_training_rows(self):
        train, hidden = holdout_split(self.tables["plays"], seed=22)
        train_pairs = set(zip(train["user_id"].tolist(), train["artist_id"].tolist()))
        for user_id, artists in hidden:
            for artist_id in artists:
                self.assertNotIn((user_id, artist_id), train_pairs)
            self.assertGreaterEqual(len(artists), 1)


if __name__ == "__main__":
    unittest.main()
