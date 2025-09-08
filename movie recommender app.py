# app.py
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# Loading the  dataset
# -------------------------
@st.cache_data
def load_data():
    # Use MovieLens 100k dataset (movies.csv, ratings.csv)
    # You can download from: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
    movies = pd.read_csv(r"C:\Users\Dell\Desktop\Elevate labs\ml-latest-small\movies.csv")
    ratings = pd.read_csv(r"C:\Users\Dell\Desktop\Elevate labs\ml-latest-small\ratings.csv")
    
    return movies, ratings

movies, ratings = load_data()

# -------------------------
# Preprocess & Build Similarity Matrix
# -------------------------
@st.cache_data
def build_similarity_matrix(movies):
    # Combine title + genres for better content-based filtering
    movies['content'] = movies['title'] + " " + movies['genres'].fillna("")
    
    # Convert text into vectors
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies['content'])
    
    # Compute cosine similarity
    similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return similarity

similarity = build_similarity_matrix(movies)

# -------------------------
# Recommendation function
# -------------------------
def recommend_movie(title, movies, similarity, top_n=10):
    if title not in movies['title'].values:
        return []
    
    # Get index of the movie
    idx = movies[movies['title'] == title].index[0]
    
    # Get similarity scores
    sim_scores = list(enumerate(similarity[idx]))
    
    # Sort movies by similarity score
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Top-N similar movies (excluding itself)
    sim_scores = sim_scores[1:top_n+1]
    
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices]['title'].values.tolist()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Movie Recommender", layout="centered")

st.title("🎬 Movie Recommendation System")
st.write("Select a movie you like, and we'll recommend similar ones!")

# Movie selection
movie_list = movies['title'].values
selected_movie = st.selectbox("Choose a movie:", movie_list)

# Show recommendations
if st.button("Recommend"):
    recommendations = recommend_movie(selected_movie, movies, similarity, top_n=10)
    st.subheader("Top Recommendations:")
    for i, rec in enumerate(recommendations, start=1):
        st.write(f"{i}. {rec}")
