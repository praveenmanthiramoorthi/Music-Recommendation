import streamlit as st

from data import load_song_data
from recommend import (
    evaluate_precision_recall,
    history_insights,
    recommend_songs,
    train_recommendation_artifacts,
)


st.set_page_config(page_title="Music Recommendation System", layout="wide")


@st.cache_data
def get_song_data():
    return load_song_data()


@st.cache_data
def get_model_metrics(top_n: int):
    return evaluate_precision_recall(top_n=top_n)


@st.cache_resource
def get_artifacts():
    return train_recommendation_artifacts()


def add_to_history(song_label: str):
    if song_label not in st.session_state.history:
        st.session_state.history.append(song_label)


def render_recommendation_card(row, button_key: str):
    with st.container():
        st.markdown("<div class='song-card'>", unsafe_allow_html=True)
        if row["image"]:
            st.image(row["image"], use_container_width=True)
        else:
            st.markdown("<div class='image-placeholder'>No Image</div>", unsafe_allow_html=True)

        st.markdown(f"### {row['track_name']}")
        st.caption(f"{row['artist_name']} | Cluster {int(row['cluster'])}")
        st.write(
            f"Similarity: `{row['similarity_score']}` | Final score: `{row['final_score']}`"
        )

        if row["preview_url"]:
            st.audio(row["preview_url"])
        else:
            st.info("Preview not available in dataset.")

        if st.button("Add to history", key=button_key):
            add_to_history(row["song_label"])
            st.success(f"Saved {row['track_name']} to your history.")

        st.markdown("</div>", unsafe_allow_html=True)


st.markdown(
    """
    <style>
        /* ── Base ── */
        .stApp {
            background: #ffffff;
            color: #111827;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background: #ffffff;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #111827 !important;
        }

        /* ── Global text ── */
        h1, h2, h3, h4, label, p, span,
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stMarkdownContainer"] strong {
            color: #111827 !important;
        }

        /* ── Captions ── */
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p {
            color: #6b7280 !important;
        }

        /* ── Hero banner ── */
        .hero {
            padding: 0.25rem 0 1rem 0;
            border-radius: 0;
            background: transparent;
            color: #111827;
            margin-bottom: 1rem;
        }
        .hero h1, .hero p { color: #111827 !important; }

        /* ── Song card ── */
        .song-card {
            background: #ffffff;
            padding: 1rem;
            border-radius: 14px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
            min-height: 100%;
        }
        .song-card h3, .song-card p,
        .song-card div, .song-card span {
            color: #111827 !important;
        }

        /* ── Image placeholder ── */
        .image-placeholder {
            height: 200px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #f1f5f9;
            color: #6b7280;
            font-weight: 600;
        }

        /* ── Metrics ── */
        div[data-testid="stMetric"] {
            background: #ffffff;
            border-radius: 12px;
            padding: 0.6rem;
            border: 1px solid #e2e8f0;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div,
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricLabel"] {
            color: #111827 !important;
        }

        /* ── Buttons ── */
        .stButton > button {
            background: #111827;
            color: #f9fafb !important;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.45rem 1.1rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
        }
        .stButton > button * {
            color: #f9fafb !important;
            fill: #f9fafb !important;
        }
        .stButton > button p,
        .stButton > button span,
        .stButton > button div {
            color: #f9fafb !important;
        }
        .stButton > button:hover {
            background: #0f172a;
            color: #f9fafb !important;
            transform: translateY(-1px);
            box-shadow: 0 8px 18px rgba(17, 24, 39, 0.18);
        }
        .stButton > button:hover * {
            color: #f9fafb !important;
            fill: #f9fafb !important;
        }

        /* ── Selectbox / Dropdown ── */
        .stSelectbox label,
        .stSlider label,
        .stToggle label {
            color: #111827 !important;
        }
        div[data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #111827 !important;
            border: 1px solid #e2e8f0 !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input {
            color: #111827 !important;
        }
        div[data-baseweb="select"] svg {
            fill: #111827 !important;
        }

        /* ── Expander ── */
        [data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] p,
        [data-testid="stExpander"] li,
        [data-testid="stExpander"] strong {
            color: #111827 !important;
        }

        /* ── Dataframe ── */
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }

        /* ── Info / Success boxes ── */
        div[data-testid="stInfo"],
        div[data-testid="stSuccess"] {
            color: #111827 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


if "history" not in st.session_state:
    st.session_state.history = []

if "last_recommendations" not in st.session_state:
    st.session_state.last_recommendations = None


df = get_song_data()
artifacts = get_artifacts()

st.markdown(
    """
    <div class="hero">
        <h1>Music Recommendation System</h1>
        <p>Hybrid recommendations using similarity, clustering, PCA visualization, and listening analytics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Controls")
    selected_song = st.selectbox("Choose a song", df["song_label"])
    top_n = st.slider("Number of recommendations", min_value=3, max_value=8, value=5)
    show_cluster_view = st.toggle("Show PCA cluster view", value=True)
    metrics = get_model_metrics(top_n)

    st.subheader("Model evaluation")
    st.metric(f"Precision@{top_n}", metrics["precision_at_k"])
    st.metric(f"Recall@{top_n}", metrics["recall_at_k"])
    st.caption("These are proxy metrics based on cluster similarity.")


col1, col2, col3 = st.columns(3)
col1.metric("Total songs", len(df))
col2.metric("Features used", 6)
col3.metric("Clusters", artifacts["df"]["cluster"].nunique())


if st.button("Recommend Songs", use_container_width=True):
    st.session_state.last_recommendations = recommend_songs(selected_song, top_n=top_n)
    add_to_history(selected_song)


recommendations = st.session_state.last_recommendations

if recommendations is not None:
    st.subheader("Recommended songs")
    card_columns = st.columns(2)

    for idx, (_, row) in enumerate(recommendations.iterrows()):
        with card_columns[idx % 2]:
            render_recommendation_card(row, button_key=f"history_{int(row['song_id'])}_{idx}")


if show_cluster_view:
    st.subheader("PCA visualization")
    cluster_view = artifacts["df"][["pca_1", "pca_2", "cluster", "track_name", "artist_name"]].copy()
    cluster_view["cluster"] = cluster_view["cluster"].astype(str)
    st.scatter_chart(cluster_view, x="pca_1", y="pca_2", color="cluster")

    highlight_df = artifacts["df"][artifacts["df"]["song_label"] == selected_song][
        ["track_name", "artist_name", "cluster", "pca_1", "pca_2"]
    ]
    st.dataframe(highlight_df, use_container_width=True)


if st.session_state.history:
    st.subheader("Your listening analytics")
    insights = history_insights(st.session_state.history)

    analytics_col1, analytics_col2 = st.columns(2)

    with analytics_col1:
        st.write("Top artists")
        st.bar_chart(insights["top_artists"])

    with analytics_col2:
        st.write("Mood summary")
        st.metric("Average energy", insights["mood"]["energy"])
        st.metric("Average valence", insights["mood"]["valence"])

        history_df = artifacts["df"][artifacts["df"]["song_label"].isin(st.session_state.history)][
            ["track_name", "artist_name", "cluster"]
        ]
        st.write("History table")
        st.dataframe(history_df, use_container_width=True)


with st.expander("Step-by-step ML improvements used in this project"):
    st.markdown(
        """
        1. **Better recommendations**
           We still use KNN, but then re-rank results using cluster match and popularity.

        2. **Dimensionality reduction**
           PCA reduces the song features to 2 dimensions so we can visualize similar songs on a scatter plot.

        3. **Clustering**
           K-Means groups songs into clusters so songs with similar audio patterns stay together.

        4. **Faster data usage**
           Dataset loading and model training are cached, and the app now uses local preview/image columns instead of repeated API calls.

        5. **Evaluation**
           Precision@K and Recall@K give a simple way to measure whether recommended songs belong to the same style group.
        """
    )
