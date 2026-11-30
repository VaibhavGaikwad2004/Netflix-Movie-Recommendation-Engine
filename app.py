
import streamlit as st
import pandas as pd
import joblib
import html

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Netflix Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101010;
    color: #FFFFFF;
}

section[data-testid="stSidebar"] {
    background-color: #191919;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #E50914;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #B3B3B3;
    font-size: 17px;
    margin-bottom: 35px;
}

.movie-card {
    background: #1E1E1E;
    border: 1px solid #333333;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    min-height: 145px;
}

.movie-title {
    font-size: 19px;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 10px;
}

.movie-year {
    color: #AAAAAA;
    font-size: 14px;
}

.movie-rating {
    color: #E50914;
    font-size: 20px;
    font-weight: bold;
    margin-top: 12px;
}

div.stButton > button {
    background-color: #E50914;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #B20710;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL AND DATA ----------------

@st.cache_resource
def load_model():
    return joblib.load("svd_model.pkl")


@st.cache_data
def load_data():
    movies = pd.read_csv("movie_titles.csv")
    ratings = pd.read_csv("user_ratings.csv")

    return movies, ratings


model = load_model()
movies, ratings = load_data()


# ---------------- SIDEBAR ----------------

st.sidebar.title("🎬 About the Project")

st.sidebar.write(
    "A personalized movie recommendation system "
    "powered by Machine Learning."
)

st.sidebar.divider()

st.sidebar.subheader("Recommendation Engine")

st.sidebar.write("""
- Collaborative Filtering
- Singular Value Decomposition (SVD)
- Hyperparameter Optimization
- Top-10 Personalized Recommendations
""")

st.sidebar.divider()

st.sidebar.caption(
    "Model: Tuned SVD\n\n"
    "RMSE: 0.9777\n\n"
    "MAE: 0.7800\n\n"
    "Training sample: 500,000 ratings"
)


# ---------------- MAIN INTERFACE ----------------

st.markdown(
    '<div class="main-title">NETFLIX MOVIE RECOMMENDER</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover movies selected for your preferences using AI.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Find Your Next Favourite Movie")

available_users = sorted(ratings["Cust_ID"].unique())

user_id = st.selectbox(
    "Select Customer ID",
    available_users,
    index=(
        available_users.index(831103)
        if 831103 in available_users else 0
    )
)

if st.button("✨ Generate My Recommendations"):

    user_history = ratings[
        ratings["Cust_ID"] == user_id
    ]

    rated_movies = set(user_history["Movie_ID"])

    unseen_movies = movies[
        ~movies["Movie_ID"].isin(rated_movies)
    ]

    predictions = []

    progress = st.progress(0, text="Generating recommendations...")

    movie_ids = unseen_movies["Movie_ID"].drop_duplicates().tolist()

    for i, movie_id in enumerate(movie_ids):

        prediction = model.predict(
            int(user_id),
            int(movie_id)
        )

        predictions.append({
            "Movie_ID": movie_id,
            "Predicted_Rating": prediction.est
        })

        if i % 100 == 0 or i == len(movie_ids) - 1:
            progress.progress(
                (i + 1) / len(movie_ids),
                text="Analyzing movie preferences..."
            )

    progress.empty()

    result = pd.DataFrame(predictions)

    result = result.sort_values(
        "Predicted_Rating",
        ascending=False
    ).head(10)

    result = result.merge(
        movies,
        on="Movie_ID",
        how="left"
    )

    st.divider()

    st.subheader("🍿 Your Top 10 Recommendations")

    st.caption(
        f"Personalized movie suggestions for Customer ID: {user_id}"
    )

    # Display recommendations in cards

    for i in range(0, len(result), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            index = i + j

            if index < len(result):

                movie = result.iloc[index]

                name = html.escape(str(movie["Name"]))
                year = (
    str(int(movie["Year"]))
    if pd.notna(movie["Year"])
    else "Unknown"
)
                rating = movie["Predicted_Rating"]

                with col:

                    st.markdown(
                        f"""
                        <div class="movie-card">
                            <div class="movie-title">
                                {index + 1}. {name}
                            </div>
                            <div class="movie-year">
                                Release Year: {year}
                            </div>
                            <div class="movie-rating">
                                ⭐ {rating:.2f} / 5
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

    st.success("Your recommendations are ready!")

    st.caption(
        "Predicted ratings are model estimates, not guaranteed user ratings."
    )
