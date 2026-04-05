from functools import lru_cache
from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).with_name("songs_dataset_expanded.csv")
FEATURE_COLUMNS = [
    "popularity",
    "danceability",
    "energy",
    "tempo",
    "valence",
    "loudness",
]


@lru_cache(maxsize=1)
def load_song_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())

    df["track_name"] = df["track_name"].fillna("Unknown Track")
    df["artist_name"] = df["artist_name"].fillna("Unknown Artist")
    df["language"] = df["language"].fillna("Unknown")
    df["preview_url"] = df["preview_url"].fillna("")
    df["image"] = df["image"].fillna("")

    df = df.drop_duplicates(subset=["track_name", "artist_name"]).reset_index(drop=True)
    df["song_id"] = df.index
    df["song_label"] = df["track_name"] + " - " + df["artist_name"]

    return df
