"""Load the HetRec 2011 Last.fm 2K tables.

The public release is the GroupLens HetRec workshop extract
(user–artist play counts, tags, and friend links). These files are the
same tables; they are stored under musicrec/data so the demo runs offline.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def _read(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path.name}. Expected the HetRec Last.fm tables in {DATA_DIR}."
        )
    # Artist names are UTF-8. Some tag values are Latin-1 bytes.
    try:
        return pd.read_csv(path, sep="\t", encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep="\t", encoding="latin-1")


def load_tables() -> dict[str, pd.DataFrame]:
    artists = _read("artists.dat").rename(columns={"id": "artist_id"})
    artists["artist_id"] = artists["artist_id"].astype(int)
    artists["name"] = artists["name"].fillna("").astype(str)

    plays = _read("user_artists.dat").rename(
        columns={"userID": "user_id", "artistID": "artist_id"}
    )
    plays["user_id"] = plays["user_id"].astype(int)
    plays["artist_id"] = plays["artist_id"].astype(int)
    plays["weight"] = plays["weight"].astype(float)

    tags = _read("tags.dat").rename(columns={"tagID": "tag_id", "tagValue": "tag"})
    tags["tag_id"] = tags["tag_id"].astype(int)
    tags["tag"] = tags["tag"].fillna("").astype(str)

    tagged = _read("user_taggedartists.dat").rename(
        columns={"userID": "user_id", "artistID": "artist_id", "tagID": "tag_id"}
    )
    tagged["user_id"] = tagged["user_id"].astype(int)
    tagged["artist_id"] = tagged["artist_id"].astype(int)
    tagged["tag_id"] = tagged["tag_id"].astype(int)

    friends = _read("user_friends.dat").rename(
        columns={"userID": "user_id", "friendID": "friend_id"}
    )
    friends["user_id"] = friends["user_id"].astype(int)
    friends["friend_id"] = friends["friend_id"].astype(int)

    return {
        "artists": artists,
        "plays": plays,
        "tags": tags,
        "tagged": tagged,
        "friends": friends,
    }
