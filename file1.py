# Ethan's Collaborative Filtering Model
# Student ID: 2411369

import pandas as pd
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split, cross_validate

# Load data
ratings = pd.read_csv('../ml-100k/u.data', sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['user_id', 'movie_id', 'rating']], reader)

# Split data
trainset, testset = train_test_split(data, test_size=0.2)

# Train SVD model (teaches AI latent factors from ratings)
model = SVD()
model.fit(trainset)

# Predict and evaluate
predictions = model.test(testset)
rmse = accuracy.rmse(predictions)
print(f'RMSE: {rmse}')

# Cross-validate for Precision/Recall (use k=5 folds)
cross_validate(model, data, measures=['RMSE', 'MAE'], cv=5, verbose=True)

# Example: Recommend top 5 for user 1
user_id = 1
all_movies = ratings['movie_id'].unique()
seen_movies = ratings[ratings['user_id'] == user_id]['movie_id']
unseen_movies = [movie for movie in all_movies if movie not in seen_movies.values]

preds = [model.predict(user_id, movie) for movie in unseen_movies]
top_preds = sorted(preds, key=lambda x: x.est, reverse=True)[:5]

movies = pd.read_csv('../ml-100k/u.item', sep='|', encoding='latin-1', usecols=[0,1], names=['movie_id', 'title'])
for pred in top_preds:
    title = movies[movies['movie_id'] == pred.iid]['title'].values[0]
    print(f'Recommended: {title} (est. rating: {pred.est:.2f})')
