from functools import lru_cache

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from data import FEATURE_COLUMNS, load_song_data


def _choose_cluster_count(total_rows: int) -> int:
    if total_rows < 12:
        return 3
    if total_rows < 40:
        return 4
    if total_rows < 80:
        return 5
    return 6


@lru_cache(maxsize=1)
def train_recommendation_artifacts():
    df = load_song_data().copy()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[FEATURE_COLUMNS])

    pca = PCA(n_components=2, random_state=42)
    pca_points = pca.fit_transform(scaled_features)
    df["pca_1"] = pca_points[:, 0]
    df["pca_2"] = pca_points[:, 1]

    cluster_count = _choose_cluster_count(len(df))
    kmeans = KMeans(n_clusters=cluster_count, n_init=10, random_state=42)
    df["cluster"] = kmeans.fit_predict(scaled_features)

    knn = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=min(len(df), 16),
    )
    knn.fit(scaled_features)

    similarity_matrix = cosine_similarity(scaled_features)

    return {
        "df": df,
        "scaled_features": scaled_features,
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "knn": knn,
        "similarity_matrix": similarity_matrix,
    }


def get_song_index(song_label: str, df: pd.DataFrame) -> int:
    match = df.index[df["song_label"] == song_label]
    if len(match) == 0:
        raise ValueError("Song not found in dataset.")
    return int(match[0])


def recommend_songs(song_label: str, top_n: int = 5) -> pd.DataFrame:
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    knn = artifacts["knn"]
    similarity_matrix = artifacts["similarity_matrix"]

    song_index = get_song_index(song_label, df)
    candidate_size = min(len(df), max(top_n * 3, 12))
    _, neighbor_indices = knn.kneighbors(
        [artifacts["scaled_features"][song_index]],
        n_neighbors=candidate_size,
    )

    seed_song = df.iloc[song_index]
    scored_rows = []

    for index in neighbor_indices[0]:
        if index == song_index:
            continue

        candidate = df.iloc[index]
        similarity_score = float(similarity_matrix[song_index][index])
        cluster_bonus = 0.10 if candidate["cluster"] == seed_song["cluster"] else 0.0
        popularity_bonus = 0.05 * (candidate["popularity"] / 100.0)
        final_score = similarity_score + cluster_bonus + popularity_bonus

        row = candidate.to_dict()
        row["similarity_score"] = round(similarity_score, 3)
        row["final_score"] = round(final_score, 3)
        scored_rows.append(row)

    recommendations = pd.DataFrame(scored_rows)
    recommendations = recommendations.sort_values(
        by=["final_score", "similarity_score"],
        ascending=False,
    )

    return recommendations.head(top_n).reset_index(drop=True)


def history_insights(history_labels: list[str]) -> dict:
    df = train_recommendation_artifacts()["df"]
    history_df = df[df["song_label"].isin(history_labels)]

    if history_df.empty:
        return {
            "top_artists": pd.Series(dtype="int64"),
            "mood": {"energy": 0.0, "valence": 0.0},
        }

    return {
        "top_artists": history_df["artist_name"].value_counts().head(5),
        "mood": {
            "energy": round(float(history_df["energy"].mean()), 2),
            "valence": round(float(history_df["valence"].mean()), 2),
        },
    }


def evaluate_precision_recall(top_n: int = 5) -> dict:
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    similarity_matrix = artifacts["similarity_matrix"]

    precision_scores = []
    recall_scores = []

    for song_index in df.index:
        seed_song = df.iloc[song_index]
        relevant_df = df[
            (df["cluster"] == seed_song["cluster"])
            & (df.index != song_index)
        ]
        relevant_set = set(relevant_df.index.tolist())

        if not relevant_set:
            continue

        ranked_indices = (
            pd.Series(similarity_matrix[song_index], index=df.index)
            .drop(song_index)
            .sort_values(ascending=False)
            .head(top_n)
            .index
        )
        recommended_set = set(ranked_indices.tolist())
        hits = len(recommended_set & relevant_set)

        precision_scores.append(hits / top_n)
        recall_scores.append(hits / len(relevant_set))

    if not precision_scores:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0}

    return {
        "precision_at_k": round(sum(precision_scores) / len(precision_scores), 3),
        "recall_at_k": round(sum(recall_scores) / len(recall_scores), 3),
    }

if __name__ == "__main__":
    trained = train_recommendation_artifacts()
    first_song = trained["df"].iloc[0]["song_label"]
    print(recommend_songs(first_song, top_n=5)[["song_label", "final_score"]])
    print(evaluate_precision_recall(top_n=5))
