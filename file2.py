# Wong's Content-based Model
# Student ID: 2404830

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

# Load data
movies = pd.read_csv('ml-100k/u.item', sep='|', encoding='latin-1', 
                     names=['movie_id', 'title', 'release_date', 'video_release', 'IMDb_URL'] + 
                     ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime', 
                      'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 
                      'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'])
ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])

# Preprocess: Combine genres into a 'features' string for TF-IDF
movies['genres'] = movies.iloc[:, 5:].apply(lambda x: ' '.join(x.index[x == 1]), axis=1)
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(movies['genres'])  # Teaches AI genre similarities

# Compute cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Function to get recommendations
def get_recommendations(movie_id, top_n=5):
    idx = movies[movies['movie_id'] == movie_id].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    return movies['title'].iloc[[i[0] for i in sim_scores]]

# Evaluate: Simulate predictions using average rating of similar movies
train_ratings, test_ratings = train_test_split(ratings, test_size=0.2)
preds = []
actuals = []
for _, row in test_ratings.iterrows():
    user_id, movie_id, actual_rating = row['user_id'], row['movie_id'], row['rating']
    seen_movies = train_ratings[train_ratings['user_id'] == user_id]['movie_id']
    if not seen_movies.empty:
        sim_movies = get_recommendations(seen_movies.iloc[0], top_n=10)['name']  # Use first seen as proxy
        sim_ratings = train_ratings[train_ratings['movie_id'].isin(sim_movies) & (train_ratings['user_id'] == user_id)]['rating']
        pred_rating = sim_ratings.mean() if not sim_ratings.empty else 3.0
        preds.append(pred_rating)
        actuals.append(actual_rating)

rmse = np.sqrt(mean_squared_error(actuals, preds))
print(f'RMSE: {rmse}')

# Example: Recommend based on movie ID 50 (Star Wars)
print('Recommendations for Star Wars:')
print(get_recommendations(50))

