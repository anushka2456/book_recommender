import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

# Load datasets
books = pd.read_csv("C:\Users\anush\OneDrive\Desktop\python Projects\book_recommendation\dataset\Books.csv", low_memory=False)
users = pd.read_csv("C:\Users\anush\OneDrive\Desktop\python Projects\book_recommendation\dataset\Users.csv.csv", low_memory=False)
ratings = pd.read_csv("C:\Users\anush\OneDrive\Desktop\python Projects\book_recommendation\dataset\Ratings.csv.csv", low_memory=False)

# Merge datasets
df = ratings.merge(books, on="ISBN")

# Popularity-based Recommendation
def get_popular_books(n=10):
    popular_books = df.groupby("Book-Title")["Book-Rating"].count().reset_index()
    popular_books = popular_books.sort_values("Book-Rating", ascending=False).head(n)
    return popular_books.to_dict(orient="records")

# Collaborative Filtering Model (Matrix Factorization - SVD)
def train_collab_filtering():
    reader = Reader(rating_scale=(0, 10))
    data = Dataset.load_from_df(ratings[["User-ID", "ISBN", "Book-Rating"]], reader)
    trainset, testset = train_test_split(data, test_size=0.2)

    model = SVD()
    model.fit(trainset)
    return model

model = train_collab_filtering()

# Function to recommend books for a user
def get_collab_recommendations(user_id, n=5):
    books_not_rated = books[~books["ISBN"].isin(ratings[ratings["User-ID"] == user_id]["ISBN"])]
    books_not_rated["predicted_rating"] = books_not_rated["ISBN"].apply(lambda x: model.predict(user_id, x).est)
    return books_not_rated.sort_values("predicted_rating", ascending=False).head(n).to_dict(orient="records")
