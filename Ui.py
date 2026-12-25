import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = "http://localhost:8000"

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")
st.write("Pick the movies you watched recently to get similar ones.")


@st.cache_data(show_spinner="Loading movie list...")
def load_titles():
    response = requests.get(f"{API}/titles", timeout=30)
    response.raise_for_status()
    return response.json()


try:
    all_titles = load_titles()
except requests.RequestException as e:
    st.error(f"Can't reach the API at {API}. Start it with `python main.py`, then reload.\n\n{e}")
    st.stop()

viewed = st.multiselect("Recently viewed movies", all_titles)
top_n = st.slider("Number of recommendations", 1, 20, 5)

if st.button("Get recommendations"):
    if not viewed:
        st.warning("Choose at least one movie.")
        st.stop()
    try:
        response = requests.get(f"{API}/recommend/recent",
                                params={"titles": viewed, "top_n": top_n}, timeout=30)
    except requests.RequestException as e:
        st.error(f"Can't reach the API: {e}")
        st.stop()
    if not response.ok:
        st.error(response.json().get("detail", "The API returned an error."))
        st.stop()

    df = pd.DataFrame(response.json()["details"])
    df.index = range(1, len(df) + 1)
    st.subheader(f"Top {len(df)} recommendations")
    st.dataframe(df, width="stretch")

    fig = px.bar(df, x="similarity", y="title", orientation="h", title="How similar each movie is")
    fig.update_yaxes(autorange="reversed", title=None)
    st.plotly_chart(fig)

    left, right = st.columns(2)
    # "Science Fiction" is the only multi-word genre that matters when splitting on spaces
    genres = (df["genres"].str.replace("Science Fiction", "Science-Fiction")
              .str.replace("TV Movie", "TV-Movie").str.split().explode().dropna())
    counts = genres.value_counts().rename_axis("genre").reset_index(name="movies")
    left.plotly_chart(px.bar(counts, x="genre", y="movies", title="Genres in your results"))
    right.plotly_chart(px.scatter(df, x="year", y="rating", size="votes", hover_name="title",
                                  title="Rating by release year (bubble size = votes)"))
