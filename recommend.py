"""
recommend.py — core ML logic for Music Recommendation System.

Includes:
  • Hybrid KNN + cluster re-ranking (original)
  • Item-based collaborative filtering (cosine similarity matrix)
  • User-based collaborative filtering (simulated via session-history profiles)
  • Preference drift analysis (window-based feature tracking over history)
  • Quantitative + qualitative evaluation suite
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from data import FEATURE_COLUMNS, load_song_data


# ─────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────

def _choose_cluster_count(total_rows: int) -> int:
    if total_rows < 12:
        return 3
    if total_rows < 40:
        return 4
    if total_rows < 80:
        return 5
    return 6


# ─────────────────────────────────────────────
# Training artifacts (cached)
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────

def get_song_index(song_label: str, df: pd.DataFrame) -> int:
    match = df.index[df["song_label"] == song_label]
    if len(match) == 0:
        raise ValueError("Song not found in dataset.")
    return int(match[0])


# ─────────────────────────────────────────────
# 1. Hybrid Recommendation (original)
# ─────────────────────────────────────────────

def recommend_songs(song_label: str, top_n: int = 5) -> pd.DataFrame:
    """Hybrid KNN + cluster-bonus + popularity-bonus recommendation."""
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


# ─────────────────────────────────────────────
# 2. Item-Based Collaborative Filtering
# ─────────────────────────────────────────────

def recommend_item_based(song_label: str, top_n: int = 5) -> pd.DataFrame:
    """
    Pure item-based CF using the pre-computed cosine similarity matrix.
    Ranks all other songs by their similarity score to the seed.
    """
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    similarity_matrix = artifacts["similarity_matrix"]

    song_index = get_song_index(song_label, df)
    sim_scores = similarity_matrix[song_index].copy()
    sim_scores[song_index] = -1  # exclude self

    top_indices = np.argsort(sim_scores)[::-1][:top_n]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = [round(sim_scores[i], 4) for i in top_indices]
    results["method"] = "Item-Based CF"
    return results.reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. User-Based Collaborative Filtering
# ─────────────────────────────────────────────

def _build_user_profile(history_labels: list[str]) -> np.ndarray | None:
    """Average the scaled feature vectors of all songs in history."""
    if not history_labels:
        return None
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    scaled = artifacts["scaled_features"]

    indices = []
    for label in history_labels:
        matches = df.index[df["song_label"] == label].tolist()
        if matches:
            indices.append(matches[0])

    if not indices:
        return None

    return np.mean(scaled[indices], axis=0, keepdims=True)


def recommend_user_based(history_labels: list[str], top_n: int = 5) -> pd.DataFrame:
    """
    User-based CF: build a user profile from listening history,
    then find songs most similar to that profile.
    """
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    scaled = artifacts["scaled_features"]

    profile = _build_user_profile(history_labels)
    if profile is None:
        return pd.DataFrame()

    sim_scores = cosine_similarity(profile, scaled)[0]

    # Mask songs already in history
    history_indices = set()
    for label in history_labels:
        matches = df.index[df["song_label"] == label].tolist()
        history_indices.update(matches)

    masked = sim_scores.copy()
    for idx in history_indices:
        masked[idx] = -1

    top_indices = np.argsort(masked)[::-1][:top_n]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = [round(masked[i], 4) for i in top_indices]
    results["method"] = "User-Based CF"
    return results.reset_index(drop=True)


# ─────────────────────────────────────────────
# 4. Compare Both CF Methods
# ─────────────────────────────────────────────

def compare_cf_methods(
    song_label: str,
    history_labels: list[str],
    top_n: int = 5,
) -> dict:
    """
    Return item-based and user-based recommendations side by side,
    along with an overlap analysis and per-feature profile comparison.
    """
    item_recs = recommend_item_based(song_label, top_n=top_n)
    user_recs = recommend_user_based(history_labels, top_n=top_n)

    item_set = set(item_recs["song_label"].tolist()) if not item_recs.empty else set()
    user_set = set(user_recs["song_label"].tolist()) if not user_recs.empty else set()
    overlap = item_set & user_set

    item_avg_sim = round(float(item_recs["similarity_score"].mean()), 4) if not item_recs.empty else 0.0
    user_avg_sim = round(float(user_recs["similarity_score"].mean()), 4) if not user_recs.empty else 0.0

    # Per-feature divergence between the seed song and user profile
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    scaled = artifacts["scaled_features"]
    scaler = artifacts["scaler"]

    seed_idx = get_song_index(song_label, df)
    seed_vector = scaled[seed_idx]
    profile = _build_user_profile(history_labels)

    feature_comparison = None
    if profile is not None:
        diff = np.abs(seed_vector - profile[0])
        feature_comparison = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Seed Value": scaler.inverse_transform([seed_vector])[0].round(3),
            "User Profile Value": scaler.inverse_transform(profile)[0].round(3),
            "Divergence": diff.round(4),
        })

    return {
        "item_based": item_recs,
        "user_based": user_recs,
        "overlap": overlap,
        "overlap_count": len(overlap),
        "item_avg_similarity": item_avg_sim,
        "user_avg_similarity": user_avg_sim,
        "feature_comparison": feature_comparison,
    }


# ─────────────────────────────────────────────
# 5. Preference Drift Analysis
# ─────────────────────────────────────────────

def analyze_preference_drift(history_labels: list[str], window: int = 3) -> dict:
    """
    Detect how the user's musical taste has shifted over time.

    We slide a window over the listening history and compute the mean
    feature vector for each window. The drift between consecutive
    windows is measured as the Euclidean distance in scaled feature space.

    Returns:
      windows        : list of window label ranges
      window_means   : raw (unscaled) feature means per window
      drift_scores   : Euclidean drift between adjacent windows
      cumulative_drift: running total drift
      dominant_shift  : which feature changed the most overall
    """
    if len(history_labels) < 2:
        return {}

    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    scaled = artifacts["scaled_features"]
    scaler = artifacts["scaler"]

    indices = []
    valid_labels = []
    for label in history_labels:
        matches = df.index[df["song_label"] == label].tolist()
        if matches:
            indices.append(matches[0])
            valid_labels.append(label)

    if len(indices) < 2:
        return {}

    # Build sliding windows
    windows = []
    window_means_scaled = []
    window_means_raw = []
    window_labels = []

    for i in range(0, max(1, len(indices) - window + 1)):
        win_idx = indices[i : i + window]
        if not win_idx:
            continue
        vec_scaled = np.mean(scaled[win_idx], axis=0)
        vec_raw = scaler.inverse_transform([vec_scaled])[0]
        window_means_scaled.append(vec_scaled)
        window_means_raw.append(vec_raw)
        short = [valid_labels[j].split(" - ")[0][:12] for j in range(i, min(i + window, len(valid_labels)))]
        window_labels.append(f"W{i+1}: {', '.join(short)}")

    if len(window_means_scaled) < 2:
        return {}

    drift_scores = []
    for i in range(1, len(window_means_scaled)):
        dist = float(np.linalg.norm(window_means_scaled[i] - window_means_scaled[i - 1]))
        drift_scores.append(round(dist, 4))

    cumulative = [round(sum(drift_scores[:i+1]), 4) for i in range(len(drift_scores))]

    # Feature that changed the most (first vs last window)
    feature_deltas = np.abs(
        np.array(window_means_scaled[-1]) - np.array(window_means_scaled[0])
    )
    dominant_feature_idx = int(np.argmax(feature_deltas))
    dominant_shift = FEATURE_COLUMNS[dominant_feature_idx]

    # Per-feature means across windows (raw values)
    feature_trend = pd.DataFrame(
        window_means_raw,
        columns=FEATURE_COLUMNS,
    )
    feature_trend.insert(0, "Window", window_labels)

    return {
        "window_labels": window_labels,
        "drift_scores": drift_scores,
        "cumulative_drift": cumulative,
        "dominant_shift": dominant_shift,
        "feature_trend": feature_trend,
        "total_drift": round(sum(drift_scores), 4),
        "max_drift": round(max(drift_scores), 4) if drift_scores else 0.0,
    }


# ─────────────────────────────────────────────
# 6. Quantitative Evaluation
# ─────────────────────────────────────────────

def evaluate_precision_recall(top_n: int = 5) -> dict:
    """Cluster-based Precision@K and Recall@K for the hybrid recommender."""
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
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "f1_at_k": 0.0}

    p = round(sum(precision_scores) / len(precision_scores), 3)
    r = round(sum(recall_scores) / len(recall_scores), 3)
    f1 = round(2 * p * r / (p + r), 3) if (p + r) > 0 else 0.0

    return {"precision_at_k": p, "recall_at_k": r, "f1_at_k": f1}


def evaluate_all_methods(top_n: int = 5) -> pd.DataFrame:
    """
    Compare Hybrid, Item-Based, and User-Based CF using cluster-based
    Precision@K, Recall@K, F1@K, and average intra-list similarity (diversity).
    """
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    similarity_matrix = artifacts["similarity_matrix"]

    rows = []

    methods = {
        "Hybrid (KNN + Cluster)": None,
        "Item-Based CF": None,
        "User-Based CF (avg profile)": None,
    }

    for method_name in methods:
        precision_scores, recall_scores, diversity_scores = [], [], []

        for song_index in df.index:
            seed_label = df.iloc[song_index]["song_label"]
            seed_song = df.iloc[song_index]
            relevant_set = set(
                df[(df["cluster"] == seed_song["cluster"]) & (df.index != song_index)].index.tolist()
            )
            if not relevant_set:
                continue

            if method_name == "Hybrid (KNN + Cluster)":
                try:
                    recs = recommend_songs(seed_label, top_n=top_n)
                    rec_indices = [get_song_index(l, df) for l in recs["song_label"]]
                except Exception:
                    continue
            elif method_name == "Item-Based CF":
                try:
                    recs = recommend_item_based(seed_label, top_n=top_n)
                    rec_indices = [get_song_index(l, df) for l in recs["song_label"]]
                except Exception:
                    continue
            else:
                # User-Based: treat the seed song as the sole history item
                try:
                    recs = recommend_user_based([seed_label], top_n=top_n)
                    if recs.empty:
                        continue
                    rec_indices = [get_song_index(l, df) for l in recs["song_label"]]
                except Exception:
                    continue

            rec_set = set(rec_indices)
            hits = len(rec_set & relevant_set)
            precision_scores.append(hits / top_n)
            recall_scores.append(hits / len(relevant_set))

            # Intra-list diversity: 1 - avg pairwise similarity
            if len(rec_indices) > 1:
                pairs = [
                    similarity_matrix[i][j]
                    for ii, i in enumerate(rec_indices)
                    for j in rec_indices[ii + 1:]
                ]
                diversity_scores.append(1 - np.mean(pairs))

        p = round(np.mean(precision_scores), 3) if precision_scores else 0.0
        r = round(np.mean(recall_scores), 3) if recall_scores else 0.0
        f1 = round(2 * p * r / (p + r), 3) if (p + r) > 0 else 0.0
        div = round(np.mean(diversity_scores), 3) if diversity_scores else 0.0
        rows.append({
            "Method": method_name,
            f"Precision@{top_n}": p,
            f"Recall@{top_n}": r,
            f"F1@{top_n}": f1,
            "Diversity": div,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 7. Qualitative Evaluation
# ─────────────────────────────────────────────

def qualitative_evaluation(song_label: str, top_n: int = 5) -> dict:
    """
    Qualitative report comparing Item-Based and Hybrid recommendations:
      • Genre/language distribution in recommendations
      • Artist diversity (unique artists / total recs)
      • Cluster coherence (% in same cluster as seed)
      • Average feature deltas vs seed
    """
    artifacts = train_recommendation_artifacts()
    df = artifacts["df"]
    seed_idx = get_song_index(song_label, df)
    seed = df.iloc[seed_idx]

    hybrid = recommend_songs(song_label, top_n=top_n)
    item = recommend_item_based(song_label, top_n=top_n)

    def _stats(recs: pd.DataFrame, label: str) -> dict:
        if recs.empty:
            return {}
        artist_div = round(recs["artist_name"].nunique() / len(recs), 3)
        cluster_coherence = round(
            (recs["cluster"] == int(seed["cluster"])).sum() / len(recs), 3
        )
        lang_dist = recs["language"].value_counts().to_dict()
        artist_dist = recs["artist_name"].value_counts().head(5).to_dict()
        # feature deltas
        feature_deltas = {}
        for col in FEATURE_COLUMNS:
            delta = round(float(abs(recs[col].mean() - seed[col])), 4)
            feature_deltas[col] = delta

        return {
            "method": label,
            "artist_diversity": artist_div,
            "cluster_coherence": cluster_coherence,
            "language_distribution": lang_dist,
            "top_artists": artist_dist,
            "feature_deltas": feature_deltas,
            "avg_similarity": round(float(recs["similarity_score"].mean()), 4),
        }

    hybrid_stats = _stats(hybrid, "Hybrid")
    item_stats = _stats(item, "Item-Based")

    # Build a side-by-side feature-delta comparison table
    comparison_rows = []
    for feat in FEATURE_COLUMNS:
        comparison_rows.append({
            "Feature": feat,
            "Hybrid Δ": hybrid_stats.get("feature_deltas", {}).get(feat, 0),
            "Item-Based Δ": item_stats.get("feature_deltas", {}).get(feat, 0),
        })
    delta_df = pd.DataFrame(comparison_rows)

    return {
        "seed_song": seed["track_name"],
        "seed_artist": seed["artist_name"],
        "seed_cluster": int(seed["cluster"]),
        "hybrid": hybrid_stats,
        "item_based": item_stats,
        "feature_delta_comparison": delta_df,
    }


# ─────────────────────────────────────────────
# 8. History Insights (original, extended)
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    trained = train_recommendation_artifacts()
    first_song = trained["df"].iloc[0]["song_label"]
    second_song = trained["df"].iloc[1]["song_label"]

    print("=== Hybrid ===")
    print(recommend_songs(first_song, top_n=5)[["song_label", "final_score"]])

    print("\n=== Item-Based CF ===")
    print(recommend_item_based(first_song, top_n=5)[["song_label", "similarity_score"]])

    print("\n=== User-Based CF ===")
    hist = [first_song, second_song]
    print(recommend_user_based(hist, top_n=5)[["song_label", "similarity_score"]])

    print("\n=== Drift ===")
    drift = analyze_preference_drift(hist + [trained["df"].iloc[2]["song_label"]])
    print(drift.get("drift_scores"), drift.get("dominant_shift"))

    print("\n=== Quantitative Eval ===")
    print(evaluate_all_methods(top_n=5))

    print("\n=== Qualitative Eval ===")
    q = qualitative_evaluation(first_song)
    print(q["hybrid"]["cluster_coherence"], q["item_based"]["cluster_coherence"])
