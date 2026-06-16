import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movies.csv")

cv = CountVectorizer()
matrix = cv.fit_transform(movies['genre'])

similarity = cosine_similarity(matrix)

def recommend(movie_name):

    movie_index = movies[movies['title'] == movie_name].index[0]

    distances = similarity[movie_index]

    movie_list = list(enumerate(distances))

    sorted_movies = sorted(movie_list,
                           reverse=True,
                           key=lambda x: x[1])

    print("\nRecommended Movies:\n")

    for movie in sorted_movies[1:6]:
        print(movies.iloc[movie[0]].title)

movie_name = input("Enter movie name: ")

recommend(movie_name)