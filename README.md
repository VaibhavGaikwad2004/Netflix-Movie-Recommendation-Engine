# Netflix-Movie-Recommendation-Engine

# 🎬 Netflix Movie Recommendation System

## 🌐 Live Demo

**Try the application online:**

🚀 [Netflix Movie Recommendation Engine – Live Application](https://netflix-movie-recommendation-engine-ufjk5xkpc79jpbe7a5hmyc.streamlit.app/)

Explore personalized movie recommendations using the interactive Streamlit application.

## 📌 Project Overview

This project focuses on building a personalized movie recommendation system using Netflix rating data.

The objective is to predict user ratings for movies and recommend movies that users are likely to enjoy using collaborative filtering techniques.

The project explores popularity-based recommendations, K-Nearest Neighbors (KNN), and Singular Value Decomposition (SVD).

## 🎯 Objectives

- Analyze Netflix movie rating data.
- Explore user rating patterns and movie popularity.
- Build a popularity-based recommendation system.
- Implement item-based collaborative filtering.
- Develop an SVD-based recommendation model.
- Optimize model performance through hyperparameter tuning.
- Generate personalized Top-10 movie recommendations.

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Scikit-Surprise
- Google Colab
- Jupyter Notebook
- Streamlit
- Git & GitHub

✨ **Key Features**

🎯 Personalized Recommendations: Generates Top-10 movie recommendations based on customer IDs.
🤖 Machine Learning: Uses SVD-based matrix factorization to predict user ratings.
📊 Multiple Algorithms: Implements Popularity-Based Filtering, KNN, and SVD.
⚡ Optimized Model: Uses hyperparameter tuning to improve recommendation accuracy.
🎬 Movie Information: Displays movie titles, release years, and predicted ratings.
🖥️ Interactive Web Application: Built using Streamlit for an easy-to-use interface.
🚫 Duplicate Recommendation Prevention: Excludes movies that users have already rated.

## 📂 Dataset

The project uses Netflix rating data containing:

| Feature | Description |
|---|---|
| Cust_ID | Unique customer identifier |
| Movie_ID | Unique movie identifier |
| Ratings | Customer rating from 1 to 5 |
| Year | Movie release year |
| Name | Movie title |

**Dataset processing:**
- Original dataset: approximately 19.7 million ratings after preprocessing.
- Randomly sampled 500,000 ratings for model development.
- 158,210 unique customers in the sample.
- 1,800 unique movies in the sample.
- No missing values or duplicate customer-movie pairs in the sample.

## ⚙️ Project Workflow

### 1. Data Preprocessing
- Loaded and cleaned Netflix rating data.
- Removed missing ratings.
- Applied the existing movie and customer filtering.
- Created a random sample of 500,000 ratings.

### 2. Exploratory Data Analysis
- Analyzed rating distributions.
- Examined movie rating counts.
- Calculated average movie ratings.
- Identified highly rated movies using a minimum rating-count threshold.

### 3. Recommendation Models

**Popularity-Based Recommendation**

Implemented a weighted rating approach to rank movies while accounting for both average ratings and rating counts.

**Item-Based Collaborative Filtering (KNNBasic)**

Used cosine similarity to identify relationships between movies based on user ratings.

**Singular Value Decomposition (SVD)**

Implemented matrix factorization to estimate user preferences and predict ratings for unseen movies.

### 4. Hyperparameter Tuning

Used GridSearchCV with three-fold cross-validation to optimize SVD hyperparameters.

Best parameters based on RMSE:

| Parameter | Value |
|---|---:|
| n_factors | 50 |
| n_epochs | 20 |
| lr_all | 0.005 |
| reg_all | 0.05 |

### 5. Model Evaluation

Models were evaluated using:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)

| Model | RMSE | MAE |
|---|---:|---:|
| KNNBasic | 1.1914 | 0.9244 |
| SVD (Default) | 0.9912 | 0.7914 |
| **SVD (Tuned)** | **0.9777** | **0.7800** |

**Final Model:** Hyperparameter-tuned SVD achieved the lowest RMSE and MAE among the evaluated models.

### 6. Personalized Recommendations

Developed a recommendation function that:
- Accepts a customer ID.
- Identifies movies already rated by the customer.
- Predicts ratings for unseen movies.
- Returns the Top-10 movies with the highest predicted ratings.
- Displays movie titles, release years, and predicted ratings.

🖥️ Streamlit Web Application

The trained SVD model is integrated into a Streamlit application.

Users can enter their customer ID and receive personalized movie recommendations through an interactive web interface.

📁 Project Structure

Netflix-Movie-Recommendation-Engine/
│
├── app.py                 # Streamlit application
├── svd_model.pkl          # Trained SVD recommendation model
├── movie_titles.csv       # Movie information dataset
├── user_ratings.csv       # User ratings dataset
├── requirements.txt       # Python dependencies
├── .gitignore             # Git ignored files
└── README.md              # Project documentation

## 🚀 How to Run

## ⚡ Installation & Execution

Follow the steps below to set up and run the Netflix Movie Recommendation Engine on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/VaibhavGaikwad2004/Netflix-Movie-Recommendation-Engine.git
```

### 2. Navigate to the Project Directory

```bash
cd Netflix-Movie-Recommendation-Engine
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**For Windows:**

```bash
venv\Scripts\activate
```

**For Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install the Required Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

### 7. Access the Application

After executing the command, Streamlit will start the application and display a local URL in your terminal.

Open the following URL in your web browser:

```text
http://localhost:8501
```

You can now interact with the Netflix Movie Recommendation Engine and explore personalized movie recommendations.

**Note:** Make sure all required project files, including `svd_model.pkl`, `movie_titles.csv`, and `user_ratings.csv`, are present in the project directory before running the application.

## 📊 Key Results

- Successfully evaluated three recommendation approaches.
- Improved SVD performance through hyperparameter tuning.
- Achieved an RMSE of 0.9777 and MAE of 0.7800 in three-fold cross-validation.
- Generated personalized Top-10 movie recommendations.
- Verified that previously rated movies were excluded from recommendations.

## ⚠️ Limitations

- Model development was performed on a random sample of 500,000 ratings rather than the complete dataset.
- Recommendations are limited to movies present in the sampled data.
- New users and movies with no rating history may receive less personalized recommendations.
- Predicted ratings may differ from actual user preferences.
- The model has not been deployed as a production application.

## 🔮 Future Improvements

- Evaluate performance using a separate held-out test set.
- Explore additional recommendation algorithms.
- Improve cold-start recommendations.
- Develop an interactive recommendation application.
- Scale model training to larger datasets.

## 👨‍💻 Author

**Vaibhav Gaikwad**

Aspiring Data Scientist | AI & Machine Learning Enthusiast

[GitHub](https://github.com/VaibhavGaikwad2004)
