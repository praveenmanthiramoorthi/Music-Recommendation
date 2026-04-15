"""
app.py — Streamlit frontend for Music Recommendation System.

Tabs:
  1. 🎵 Recommendations  — Hybrid / Item-Based / User-Based CF
  2. 📊 CF Comparison    — Side-by-side analysis & overlap
  3. 📈 Preference Drift — Window-based taste drift over history
  4. 🔬 Evaluation       — Quant (Precision/Recall/F1/Diversity) + Qualitative
  5. 🎧 Analytics        — Listening history analytics (original)
"""

import streamlit as st

from data import load_song_data
from recommend import (
    analyze_preference_drift,
    compare_cf_methods,
    evaluate_all_methods,
    evaluate_precision_recall,
    history_insights,
    qualitative_evaluation,
    recommend_item_based,
    recommend_songs,
    recommend_user_based,
    train_recommendation_artifacts,
)

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Music Recommendation System",
    page_icon="🎵",
    layout="wide",
)

# ─────────────────────────────────────────────
# Global styles
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        /* ── Base ── */
        .stApp {
            background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
            color: #e2e8f0;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background: transparent;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(12px);
            border-right: 1px solid rgba(255,255,255,0.1);
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #e2e8f0 !important;
        }

        /* ── Global text ── */
        h1, h2, h3, h4, label, p, span,
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stMarkdownContainer"] strong {
            color: #e2e8f0 !important;
        }

        /* ── Captions ── */
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p {
            color: #94a3b8 !important;
        }

        /* ── Hero banner ── */
        .hero {
            background: linear-gradient(135deg, rgba(124,58,237,0.3) 0%, rgba(59,130,246,0.3) 100%);
            border: 1px solid rgba(124,58,237,0.4);
            border-radius: 20px;
            padding: 2rem 2.5rem;
            margin-bottom: 1.5rem;
            backdrop-filter: blur(10px);
        }
        .hero h1 { color: #f1f5f9 !important; font-size: 2.2rem; font-weight: 700; margin: 0 0 0.5rem 0; }
        .hero p  { color: #cbd5e1 !important; font-size: 1rem; margin: 0; }

        /* ── Song card ── */
        .song-card {
            background: rgba(255,255,255,0.07);
            padding: 1.2rem;
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.12);
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
            backdrop-filter: blur(8px);
            min-height: 100%;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .song-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 32px rgba(124,58,237,0.25);
        }
        .song-card h3, .song-card p,
        .song-card div, .song-card span {
            color: #e2e8f0 !important;
        }

        /* ── Image placeholder ── */
        .image-placeholder {
            height: 180px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(124,58,237,0.15);
            color: #94a3b8;
            font-weight: 600;
            border: 1px dashed rgba(124,58,237,0.3);
        }

        /* ── Method badge ── */
        .method-badge {
            display: inline-block;
            background: linear-gradient(135deg, #7c3aed, #3b82f6);
            color: #fff !important;
            border-radius: 20px;
            padding: 0.2rem 0.7rem;
            font-size: 0.75rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        /* ── Metrics ── */
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.07);
            border-radius: 14px;
            padding: 0.8rem 1rem;
            border: 1px solid rgba(255,255,255,0.1);
            backdrop-filter: blur(8px);
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div,
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricLabel"] {
            color: #e2e8f0 !important;
        }

        /* ── Buttons ── */
        .stButton > button {
            background: linear-gradient(135deg, #7c3aed, #3b82f6);
            color: #fff !important;
            border: none;
            border-radius: 12px;
            font-weight: 600;
            padding: 0.5rem 1.3rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .stButton > button * { color: #fff !important; }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 22px rgba(124,58,237,0.4);
        }

        /* ── Selectbox / Dropdown ── */
        .stSelectbox label, .stSlider label, .stToggle label, .stRadio label {
            color: #e2e8f0 !important;
        }
        div[data-baseweb="select"] > div {
            background: rgba(255,255,255,0.08) !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(255,255,255,0.15) !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input { color: #e2e8f0 !important; }
        div[data-baseweb="select"] svg     { fill: #e2e8f0 !important; }

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {
            background: rgba(255,255,255,0.05);
            border-radius: 14px;
            padding: 4px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            color: #94a3b8 !important;
            border-radius: 10px;
            font-weight: 500;
            padding: 0.4rem 1rem;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #7c3aed, #3b82f6) !important;
            color: #fff !important;
        }

        /* ── Expander ── */
        [data-testid="stExpander"] {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 14px;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] p,
        [data-testid="stExpander"] li,
        [data-testid="stExpander"] strong { color: #e2e8f0 !important; }

        /* ── Dataframe ── */
        [data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
        [data-testid="stDataFrame"] * { color: #e2e8f0 !important; }

        /* ── Info / success ── */
        div[data-testid="stInfo"],
        div[data-testid="stSuccess"],
        div[data-testid="stWarning"] { color: #e2e8f0 !important; }

        /* ── Section header ── */
        .section-header {
            font-size: 1.3rem;
            font-weight: 700;
            color: #a78bfa !important;
            border-left: 4px solid #7c3aed;
            padding-left: 0.75rem;
            margin: 1.5rem 0 1rem 0;
        }

        /* ── Insight box ── */
        .insight-box {
            background: rgba(124,58,237,0.12);
            border: 1px solid rgba(124,58,237,0.3);
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .insight-box p { color: #c4b5fd !important; margin: 0; }

        /* ── Comparison table header ── */
        .compare-label {
            background: rgba(59,130,246,0.15);
            border: 1px solid rgba(59,130,246,0.3);
            border-radius: 10px;
            padding: 0.5rem 1rem;
            text-align: center;
            font-weight: 700;
            color: #93c5fd !important;
            margin-bottom: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_recommendations" not in st.session_state:
    st.session_state.last_recommendations = None
if "last_method" not in st.session_state:
    st.session_state.last_method = "Hybrid"

# ─────────────────────────────────────────────
# Cached data & artifacts
# ─────────────────────────────────────────────

@st.cache_data
def get_song_data():
    return load_song_data()


@st.cache_data
def get_model_metrics(top_n: int):
    return evaluate_precision_recall(top_n=top_n)


@st.cache_resource
def get_artifacts():
    return train_recommendation_artifacts()


@st.cache_data
def get_eval_table(top_n: int):
    return evaluate_all_methods(top_n=top_n)


df = get_song_data()
artifacts = get_artifacts()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def add_to_history(song_label: str):
    if song_label not in st.session_state.history:
        st.session_state.history.append(song_label)


def render_recommendation_card(row, button_key: str, method_label: str = ""):
    with st.container():
        st.markdown("<div class='song-card'>", unsafe_allow_html=True)
        if method_label:
            st.markdown(
                f"<span class='method-badge'>{method_label}</span>",
                unsafe_allow_html=True,
            )
        if row.get("image"):
            st.image(row["image"], use_container_width=True)
        else:
            st.markdown("<div class='image-placeholder'>🎵 No Image</div>", unsafe_allow_html=True)

        st.markdown(f"### {row['track_name']}")
        st.caption(f"{row['artist_name']} | Cluster {int(row['cluster'])}")
        sim = row.get("similarity_score", row.get("final_score", "—"))
        st.write(f"Similarity score: `{sim}`")

        if row.get("preview_url"):
            st.audio(row["preview_url"])
        else:
            st.info("No preview available.")

        if st.button("➕ Add to history", key=button_key):
            add_to_history(row["song_label"])
            st.success(f"Saved **{row['track_name']}** to history.")

        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Hero banner
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>🎵 Music Recommendation System</h1>
        <p>Hybrid · Item-Based CF · User-Based CF · Preference Drift · Quantitative & Qualitative Evaluation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Sidebar controls
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")
    selected_song = st.selectbox("🎶 Choose a seed song", df["song_label"])
    top_n = st.slider("Number of recommendations", min_value=3, max_value=8, value=5)
    show_cluster_view = st.toggle("Show PCA cluster view", value=True)

    st.divider()
    st.subheader("📊 Quick metrics")
    metrics = get_model_metrics(top_n)
    st.metric(f"Precision@{top_n}", metrics["precision_at_k"])
    st.metric(f"Recall@{top_n}", metrics["recall_at_k"])
    st.metric(f"F1@{top_n}", metrics["f1_at_k"])
    st.caption("Cluster-based proxy metrics for the Hybrid model.")

    st.divider()
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Songs", len(df))
    col_b.metric("Features", 6)
    col_c.metric("Clusters", artifacts["df"]["cluster"].nunique())

# ─────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎵 Recommendations",
    "📊 CF Comparison",
    "📈 Preference Drift",
    "🔬 Evaluation",
    "🎧 Analytics",
])


# ══════════════════════════════════════════════
# TAB 1 — RECOMMENDATIONS
# ══════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>Choose a recommendation method</div>", unsafe_allow_html=True)

    method = st.radio(
        "Method",
        ["Hybrid (KNN + Cluster)", "Item-Based CF", "User-Based CF"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if st.button("🎯 Get Recommendations", use_container_width=True):
        if method == "Hybrid (KNN + Cluster)":
            recs = recommend_songs(selected_song, top_n=top_n)
        elif method == "Item-Based CF":
            recs = recommend_item_based(selected_song, top_n=top_n)
        else:  # User-Based CF
            if not st.session_state.history:
                st.warning("Add songs to your history first (via Recommendations) to use User-Based CF.")
                recs = None
            else:
                recs = recommend_user_based(st.session_state.history, top_n=top_n)

        if recs is not None and not recs.empty:
            st.session_state.last_recommendations = recs
            st.session_state.last_method = method
            add_to_history(selected_song)

    recs = st.session_state.last_recommendations
    if recs is not None and not recs.empty:
        st.markdown(
            f"<div class='section-header'>Results — {st.session_state.last_method}</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for idx, (_, row) in enumerate(recs.iterrows()):
            with cols[idx % 2]:
                render_recommendation_card(
                    row,
                    button_key=f"tab1_{int(row['song_id'])}_{idx}",
                    method_label=st.session_state.last_method,
                )

    if show_cluster_view:
        st.markdown("<div class='section-header'>PCA Cluster Visualization</div>", unsafe_allow_html=True)
        cluster_view = artifacts["df"][["pca_1", "pca_2", "cluster", "track_name", "artist_name"]].copy()
        cluster_view["cluster"] = cluster_view["cluster"].astype(str)
        st.scatter_chart(cluster_view, x="pca_1", y="pca_2", color="cluster")

        highlight = artifacts["df"][artifacts["df"]["song_label"] == selected_song][
            ["track_name", "artist_name", "cluster", "pca_1", "pca_2"]
        ]
        st.dataframe(highlight, use_container_width=True)


# ══════════════════════════════════════════════
# TAB 2 — CF COMPARISON
# ══════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>User-Based vs Item-Based CF</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class='insight-box'>
        <p>
        <strong>Item-Based CF</strong> finds songs with the highest audio feature similarity to your chosen seed.<br>
        <strong>User-Based CF</strong> builds a taste profile from your listening history, then matches the closest songs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🔍 Run CF Comparison", use_container_width=True):
        history = st.session_state.history if st.session_state.history else [selected_song]
        comparison = compare_cf_methods(selected_song, history_labels=history, top_n=top_n)
        st.session_state["cf_comparison"] = comparison

    if "cf_comparison" in st.session_state:
        comp = st.session_state["cf_comparison"]

        # ── Metrics row ──
        m1, m2, m3 = st.columns(3)
        m1.metric("Item-Based avg similarity", comp["item_avg_similarity"])
        m2.metric("User-Based avg similarity", comp["user_avg_similarity"])
        m3.metric("Overlapping songs", comp["overlap_count"])

        if comp["overlap"]:
            st.success(f"Both methods agree on: **{', '.join(comp['overlap'])}**")
        else:
            st.info("No overlapping recommendations between the two methods.")

        # ── Side-by-side results ──
        col_item, col_user = st.columns(2)

        with col_item:
            st.markdown("<div class='compare-label'>📀 Item-Based CF</div>", unsafe_allow_html=True)
            item_df = comp["item_based"]
            if not item_df.empty:
                for idx, (_, row) in enumerate(item_df.iterrows()):
                    render_recommendation_card(
                        row,
                        button_key=f"item_{int(row['song_id'])}_{idx}",
                        method_label="Item-Based",
                    )
            else:
                st.info("No item-based results.")

        with col_user:
            st.markdown("<div class='compare-label'>👤 User-Based CF</div>", unsafe_allow_html=True)
            user_df = comp["user_based"]
            if not user_df.empty:
                for idx, (_, row) in enumerate(user_df.iterrows()):
                    render_recommendation_card(
                        row,
                        button_key=f"user_{int(row['song_id'])}_{idx}",
                        method_label="User-Based",
                    )
            else:
                st.info("Add songs to history for User-Based results.")

        # ── Feature divergence ──
        if comp["feature_comparison"] is not None:
            st.markdown("<div class='section-header'>Feature: Seed vs User Profile</div>", unsafe_allow_html=True)
            st.dataframe(comp["feature_comparison"], use_container_width=True)
            st.caption(
                "Divergence = |seed feature value − user profile mean|. "
                "High divergence means the recommended songs explore different audio dimensions."
            )
    else:
        st.info("Click **Run CF Comparison** above to generate results.")


# ══════════════════════════════════════════════
# TAB 3 — PREFERENCE DRIFT
# ══════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>User Preference Drift Analysis</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class='insight-box'>
        <p>Track how your musical taste shifts over listening sessions.
        Each <strong>window</strong> covers a consecutive group of songs. 
        Drift is measured as Euclidean distance between adjacent window feature profiles in scaled space.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = st.session_state.history
    window_size = st.slider("Window size (songs per window)", 2, 5, 3)

    if len(history) < 2:
        st.warning("You need at least 2 songs in your history to run drift analysis. Use Tab 1 to add songs.")
    else:
        drift_data = analyze_preference_drift(history, window=window_size)

        if not drift_data:
            st.info("Not enough distinct window points — try adding more songs.")
        else:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Total drift", drift_data["total_drift"])
            d2.metric("Max window drift", drift_data["max_drift"])
            d3.metric("Windows analysed", len(drift_data["window_labels"]))
            d4.metric("Most shifted feature", drift_data["dominant_shift"])

            if len(drift_data["drift_scores"]) >= 1:
                st.markdown("<div class='section-header'>Window-by-Window Drift</div>", unsafe_allow_html=True)
                drift_chart_df = {
                    "Window Transition": [
                        f"{drift_data['window_labels'][i]} → {drift_data['window_labels'][i+1]}"
                        for i in range(len(drift_data["drift_scores"]))
                    ],
                    "Drift Score": drift_data["drift_scores"],
                    "Cumulative Drift": drift_data["cumulative_drift"],
                }
                import pandas as _pd
                drift_chart = _pd.DataFrame(drift_chart_df)
                st.bar_chart(drift_chart.set_index("Window Transition")["Drift Score"])

                st.markdown("<div class='section-header'>Cumulative Drift Over Time</div>", unsafe_allow_html=True)
                st.line_chart(drift_chart.set_index("Window Transition")["Cumulative Drift"])

            st.markdown("<div class='section-header'>Feature Trend Table</div>", unsafe_allow_html=True)
            st.dataframe(drift_data["feature_trend"], use_container_width=True)
            st.caption(
                "Each row is the average raw feature value for that listening window. "
                "Compare rows to see which dimensions of your taste are shifting."
            )

            # Insight callout
            dom = drift_data["dominant_shift"]
            st.markdown(
                f"""<div class='insight-box'>
                <p>🔍 <strong>Key insight:</strong>
                Your preference shifted most in <strong>{dom}</strong> over your listening history.
                {'High energy drift suggests you are moving between chill and intense tracks.' if dom == 'energy' else ''}
                {'Valence drift indicates mood swings between bright and melancholic songs.' if dom == 'valence' else ''}
                {'Tempo drift points to alternating between slow ballads and up-tempo tracks.' if dom == 'tempo' else ''}
                </p></div>""",
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════
# TAB 4 — EVALUATION
# ══════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Quantitative Evaluation</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class='insight-box'>
        <p>
        <strong>Precision@K</strong>: fraction of top-K recommendations that are truly relevant (same cluster).<br>
        <strong>Recall@K</strong>: fraction of all relevant songs that appear in top-K.<br>
        <strong>F1@K</strong>: harmonic mean of Precision@K and Recall@K.<br>
        <strong>Diversity</strong>: 1 − average pairwise similarity within a recommendation list (higher = more varied).
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("⚙️ Run Full Quantitative Evaluation", use_container_width=True):
        with st.spinner("Evaluating all three methods…"):
            eval_df = get_eval_table(top_n)
            st.session_state["eval_df"] = eval_df

    if "eval_df" in st.session_state:
        eval_df = st.session_state["eval_df"]
        st.dataframe(eval_df, use_container_width=True)

        # Bar charts
        eval_melted_p = eval_df.set_index("Method")[[f"Precision@{top_n}", f"Recall@{top_n}", f"F1@{top_n}"]]
        st.markdown("<div class='section-header'>Precision / Recall / F1 per Method</div>", unsafe_allow_html=True)
        st.bar_chart(eval_melted_p)

        st.markdown("<div class='section-header'>Recommendation Diversity per Method</div>", unsafe_allow_html=True)
        st.bar_chart(eval_df.set_index("Method")[["Diversity"]])

        # Interpretation
        best_precision = eval_df.loc[eval_df[f"Precision@{top_n}"].idxmax(), "Method"]
        best_diversity = eval_df.loc[eval_df["Diversity"].idxmax(), "Method"]
        st.markdown(
            f"""<div class='insight-box'>
            <p>
            ✅ <strong>Best Precision:</strong> {best_precision}<br>
            🎲 <strong>Most Diverse:</strong> {best_diversity}
            </p>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.info("Click the button above to run the evaluation. This may take a few seconds.")

    # ── Qualitative Evaluation ──
    st.markdown("<div class='section-header'>Qualitative Evaluation</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='insight-box'>
        <p>Qualitative metrics examine <strong>what</strong> the recommendations look like —
        artist diversity, cluster coherence, language spread, and how similar the recommended
        audio features are to the seed song.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🔎 Run Qualitative Evaluation", use_container_width=True):
        with st.spinner("Analysing recommendation quality…"):
            qual = qualitative_evaluation(selected_song, top_n=top_n)
            st.session_state["qual"] = qual

    if "qual" in st.session_state:
        q = st.session_state["qual"]

        st.info(
            f"**Seed song**: {q['seed_song']} by {q['seed_artist']}  |  "
            f"Cluster: {q['seed_cluster']}"
        )

        col_h, col_i = st.columns(2)

        def _render_qual(col, stats: dict, title: str):
            with col:
                st.markdown(f"<div class='compare-label'>{title}</div>", unsafe_allow_html=True)
                if not stats:
                    st.info("No data.")
                    return
                ma, mb = st.columns(2)
                ma.metric("Artist Diversity", stats["artist_diversity"], help="Unique artists / total recs (1 = all unique)")
                mb.metric("Cluster Coherence", stats["cluster_coherence"], help="Fraction of recs in same cluster as seed")
                st.write("**Language distribution:**")
                import pandas as _pd
                lang_df = _pd.DataFrame(
                    list(stats["language_distribution"].items()),
                    columns=["Language", "Count"],
                )
                st.dataframe(lang_df, use_container_width=True, hide_index=True)
                st.write("**Top recommended artists:**")
                art_df = _pd.DataFrame(
                    list(stats["top_artists"].items()),
                    columns=["Artist", "Count"],
                )
                st.dataframe(art_df, use_container_width=True, hide_index=True)
                st.metric("Avg Similarity to Seed", stats["avg_similarity"])

        _render_qual(col_h, q["hybrid"], "🔀 Hybrid Method")
        _render_qual(col_i, q["item_based"], "📀 Item-Based CF")

        st.markdown("<div class='section-header'>Feature Delta: Hybrid vs Item-Based</div>", unsafe_allow_html=True)
        st.dataframe(q["feature_delta_comparison"], use_container_width=True)
        st.caption(
            "Δ = |mean feature value of recommendations − seed feature value|. "
            "Lower Δ means recommendations stay close to the seed song's audio profile."
        )
    else:
        st.info("Click **Run Qualitative Evaluation** to see results for the selected song.")


# ══════════════════════════════════════════════
# TAB 5 — ANALYTICS
# ══════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-header'>Your Listening Analytics</div>", unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No history yet. Recommend songs and add them to history via Tab 1.")
    else:
        insights = history_insights(st.session_state.history)

        ana1, ana2 = st.columns(2)
        with ana1:
            st.write("**Top artists in history**")
            st.bar_chart(insights["top_artists"])

        with ana2:
            st.write("**Mood profile**")
            st.metric("Average energy", insights["mood"]["energy"])
            st.metric("Average valence", insights["mood"]["valence"])

            history_df = artifacts["df"][artifacts["df"]["song_label"].isin(st.session_state.history)][
                ["track_name", "artist_name", "cluster"]
            ]
            st.write("**History table**")
            st.dataframe(history_df, use_container_width=True)

        if st.button("🗑️ Clear history"):
            st.session_state.history = []
            st.session_state.last_recommendations = None
            st.rerun()


# ─────────────────────────────────────────────
# Expander — ML improvements log
# ─────────────────────────────────────────────
with st.expander("📚 Step-by-step ML improvements in this project"):
    st.markdown(
        """
        1. **Hybrid Recommendation (KNN + Cluster bonus)**
           KNN retrieves candidates; cluster match and popularity re-rank them.

        2. **Item-Based Collaborative Filtering**
           Uses the pre-computed cosine similarity matrix to directly rank all songs
           by feature closeness to the seed — no cluster bonus, purely content-driven.

        3. **User-Based Collaborative Filtering**
           Aggregates the user's listening history into a single feature profile vector.
           Songs are ranked by similarity to this profile, personalising recommendations.

        4. **Preference Drift Analysis**
           Sliding windows over the listening history detect which audio features
           (energy, valence, tempo, …) are drifting over time.

        5. **Quantitative Evaluation (Precision/Recall/F1/Diversity)**
           All three methods are benchmarked against cluster-based relevance labels,
           and intra-list diversity (1 − avg pairwise similarity) is reported.

        6. **Qualitative Evaluation**
           Examines artist diversity, cluster coherence, language distribution,
           and per-feature distance from the seed for Hybrid vs Item-Based.

        7. **Dimensionality Reduction & Clustering**
           PCA → 2D scatter; K-Means groups songs for visual and algorithmic use.

        8. **Caching**
           Data loading, model artifacts, and heavy evaluations are cached for speed.
        """
    )
