"""Print a listener's shelves and the offline scores."""

from musicrec.dataset import load_tables
from musicrec.engine import MusicRecommender
from musicrec.evaluate import evaluate


def _pick_listener(model: MusicRecommender) -> int:
    """Prefer a listener whose heaviest artists are shared and similarly tagged.

    A private one-listener name makes every shelf look arbitrary. The offline
    numbers still use every listener, not this one person.
    """
    best_user = None
    best_score = -1
    for user_id, played in model.shelves.user_artists.items():
        top = sorted(played, key=lambda item: item[1], reverse=True)[:5]
        if len(top) < 5:
            continue
        if any(model.shelves.listener_count.get(artist_id, 0) < 20 for artist_id, _weight in top):
            continue
        tags = [model.tags.primary_tag.get(artist_id) for artist_id, _weight in top]
        if any(tag is None for tag in tags):
            continue
        coherence = max(tags.count(tag) for tag in set(tags))
        linked = sum(1 for friend in model.shelves.friends.get(user_id, []) if friend in model.seen)
        score = coherence * 100 + linked
        if score > best_score:
            best_score = score
            best_user = user_id
    if best_user is None:
        raise RuntimeError("No listener with enough shared history to demo.")
    return best_user


def _line(model: MusicRecommender, artist_id: int) -> str:
    tag = model.tags.primary_tag.get(artist_id, "untagged")
    return f"  {model.name(artist_id)}  [{tag}]"


def main():
    tables = load_tables()
    plays = tables["plays"]
    print("Marlow / Last.fm listener graph")
    print(f"  listeners {plays['user_id'].nunique()}")
    print(f"  artists   {plays['artist_id'].nunique()}")
    print(f"  plays     {len(plays)}")
    print(f"  tags      {tables['tags']['tag_id'].nunique()}")
    print(f"  friend links {len(tables['friends'])}")

    model = MusicRecommender().fit(
        plays,
        tables["artists"],
        tables["tagged"],
        tables["tags"],
        tables["friends"],
    )
    user_id = _pick_listener(model)
    own = sorted(model.shelves.user_artists[user_id], key=lambda item: item[1], reverse=True)
    print(f"\nListener {user_id} has played {len(own)} artists. Heaviest plays:")
    for artist_id, weight in own[:5]:
        print(f"  {model.name(artist_id)}  plays={weight:.0f}")

    seed = next(
        (artist_id for artist_id, _weight in own if model.shelves.listener_count.get(artist_id, 0) >= 15),
        own[0][0],
    )
    sections = [
        ("Because these tags match", "content"),
        ("People with a similar play pattern", "svd"),
        ("Blend of both", "hybrid"),
        ("Same blend, tags spread out", "hybrid_diverse"),
        ("Friends have been playing", "friends"),
        ("Widely played right now", "popular"),
    ]
    for title, method in sections:
        print(f"\n{title}")
        for artist_id in model.recommend(user_id, k=5, method=method):
            print(_line(model, artist_id))

    print(f"\nListeners who play {model.name(seed)} also play")
    for artist_id in model.also_played(seed, k=5):
        print(_line(model, artist_id))

    print("\nHeld-out artists, top 10. Higher is better. Coverage is the share of the catalog that showed up.")
    rows = evaluate(tables)
    header = f"{'method':<16} {'P@10':>8} {'R@10':>8} {'NDCG@10':>8} {'coverage':>9}"
    print(header)
    for row in rows:
        print(
            f"{row['method']:<16} {row['precision_at_10']:8.4f} {row['recall_at_10']:8.4f} "
            f"{row['ndcg_at_10']:8.4f} {row['coverage']:9.4f}"
        )
    print(f"\nListeners scored: {rows[0]['users']}")
    print(f"SVD variance captured by 32 factors: {rows[0]['svd_variance_captured']:.3f}")
    print(f"Tag vocabulary after the stop list: {rows[0]['tag_vocabulary']}")
    friends_row = next(row for row in rows if row["method"] == "friends")
    print(f"Friend shelf fell back to the global chart for {friends_row['friend_fallbacks']} scored listeners.")
    return rows


if __name__ == "__main__":
    main()
