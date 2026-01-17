import pickle
import streamlit as st
import requests
import pandas as pd

# ---------------- CONFIG ----------------
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

MOVIE_DICT_PATH = r"C:\Users\Subash\OneDrive\Documents\MRS\Model\movie_dict.pkl"
SIMILARITY_PATH = r"C:\Users\Subash\OneDrive\Documents\MRS\Model\cosine_sim.pkl"

st.set_page_config(page_title="Movie Recommender", layout="wide")

# ---------------- FUNCTIONS ----------------
@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
        data = requests.get(url, timeout=5).json()
        poster_path = data.get("poster_path")
        if poster_path:
            return POSTER_BASE_URL + poster_path
    except:
        pass
    return "https://via.placeholder.com/300x450?text=No+Image"


def recommend(movie):
    index = movies[movies["title"] == movie].index[0]
    distances = sorted(
        list(enumerate(similarity[index])),
        reverse=True,
        key=lambda x: x[1]
    )

    names = []
    posters = []

    for i in distances[1:6]:
        movie_id = movies.iloc[i[0]].movie_id
        names.append(movies.iloc[i[0]].title)
        posters.append(fetch_poster(movie_id))

    return names, posters


# ---------------- LOAD DATA (CRITICAL FIX) ----------------
raw_movies = pickle.load(open(MOVIE_DICT_PATH, "rb"))

# ✅ AUTO-CONVERT TO DATAFRAME
if isinstance(raw_movies, dict):
    movies = pd.DataFrame(raw_movies)

elif isinstance(raw_movies, list):
    movies = pd.DataFrame(raw_movies)

elif isinstance(raw_movies, pd.DataFrame):
    movies = raw_movies

else:
    st.error("Unsupported movie_dict.pkl format")
    st.stop()

similarity = pickle.load(open(SIMILARITY_PATH, "rb"))

# ---------------- UI ----------------
st.title("🎬 Movie Recommender System")
st.write("Content-based recommendation using cosine similarity")

movie_list = movies["title"].tolist()

selected_movie = st.selectbox(
    "Select a movie",
    movie_list
)

if st.button("Show Recommendation"):
    names, posters = recommend(selected_movie)

    cols = st.columns(5)
    for i in range(5):
        with cols[i]:
            st.text(names[i])
            st.image(posters[i], use_container_width=True)
