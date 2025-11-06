import streamlit as st
import pickle
import pandas as pd
import requests
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# TMDB POSTER FETCHER
@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=54b1a2a304016b5b2182a3273944da46&language=en-US"

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))

    try:
        response = session.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return "https://image.tmdb.org/t/p/w500/" + poster_path
        else:
            return "https://via.placeholder.com/500x750?text=No+Poster"
    except Exception as e:
        print(f"Error fetching poster for {movie_id}: {e}")
        return "https://via.placeholder.com/500x750?text=Error"


# RECOMMENDATION FUNCTION
def recommend(movie):
    movie_index = movies[movies["title"] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:
        movie_id = movies.iloc[i[0]].movie_id
        recommended_movies.append(movies.iloc[i[0]].title)
        time.sleep(0.25)
        recommended_posters.append(fetch_poster(movie_id))

    return recommended_movies, recommended_posters


# LOAD MOVIE DATA
st.title("🎬 Movie Recommender System")

movies_dict = pickle.load(open("movies_dict.pkl", "rb"))
movies = pd.DataFrame(movies_dict)

# 🧮 BUILD SIMILARITY MATRIX (no .pkl file needed)
st.write("🔄 Calculating similarity matrix... (this may take a few seconds)")

# Pick best available text column(s)
if "tags" in movies.columns:
    text_data = movies["tags"]
elif "overview" in movies.columns:
    text_data = movies["overview"].fillna("")
else:
    st.error("No suitable text column found (expected 'tags' or 'overview').")
    st.stop()

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(text_data.values.astype('U')).toarray()
similarity = cosine_similarity(vectors)

st.success("✅ Similarity matrix calculated successfully!")


# UI
selected_movie_name = st.selectbox(
    "Type or select a movie from the dropdown",
    movies["title"].values
)

if st.button("Recommend"):
    names, posters = recommend(selected_movie_name)
    cols = st.columns(5)
    for col, name, poster in zip(cols, names, posters):
        with col:
            st.text(name)
            st.image(poster)
