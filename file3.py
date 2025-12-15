# Thien's Hybrid Model
# Student ID: 2401621

import pandas as pd
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load data (same as above)
ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])
movies = pd.read_csv('ml-100k/u.item', sep='|', encoding='latin-1', 
                     names=['movie_id', 'title', 'release_date', 'video_release', 'IMDb_URL'] + 
                     ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime', 
                      'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 
                      'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'])

# Content part: TF-IDF on genres
movies['genres'] = movies.iloc[:, 5:].apply(lambda x: ' '.join(x.index[x == 1]), axis=1)
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(movies['genres'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Collaborative part: SVD
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['user_id', 'movie_id', 'rating']], reader)
trainset, testset = train_test_split(data, test_size=0.2)
svd = SVD()
svd.fit(trainset)

# Hybrid prediction: Average SVD est. + content sim score (weighted 0.7 collab + 0.3 content)
def hybrid_predict(user_id, movie_id, weight_collab=0.7):
    collab_pred = svd.predict(user_id, movie_id).est
    user_seen = ratings[ratings['user_id'] == user_id]['movie_id']
    if not user_seen.empty:
        seen_idx = movies[movies['movie_id'].isin(user_seen)].index
        sim_scores = cosine_sim[movies[movies['movie_id'] == movie_id].index[0]][seen_idx]
        content_pred = np.mean(sim_scores) * 5  # Scale to 1-5
    else:
        content_pred = 3.0
    return weight_collab * collab_pred + (1 - weight_collab) * content_pred

# Evaluate on testset
preds = [hybrid_predict(pred.uid, pred.iid) for pred in testset]
actuals = [pred.r_ui for pred in testset]
rmse = np.sqrt(np.mean((np.array(preds) - np.array(actuals)) ** 2))
print(f'Hybrid RMSE: {rmse}')

# Example: Top 5 for user 1
all_movies = ratings['movie_id'].unique()
seen_movies = ratings[ratings['user_id'] == 1]['movie_id']
unseen_movies = [m for m in all_movies if m not in seen_movies.values]
hybrid_preds = [(movie, hybrid_predict(1, movie)) for movie in unseen_movies]
top_preds = sorted(hybrid_preds, key=lambda x: x[1], reverse=True)[:5]

for movie_id, est in top_preds:
    title = movies[movies['movie_id'] == movie_id]['title'].values[0]
    print(f'Recommended: {title} (est. rating: {est:.2f})')
