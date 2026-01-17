import pandas as pd
import numpy as np
import ast

movies=pd.read_csv(r'C:\Users\Subash\OneDrive\Documents\MRS\Dataset\tmdb_5000_movies.csv')
credits=pd.read_csv(r'C:\Users\Subash\OneDrive\Documents\MRS\Dataset\tmdb_5000_credits.csv')

movies=movies.merge(credits,on='title')

movies=movies[['movie_id','title','overview','genres','keywords','cast','crew']]

movies.dropna(inplace=True)

def convert(obj):
    l=[]
    for i in ast.literal_eval(obj):
            l.append(i['name'])
    return l   

movies['genres']=movies['genres'].apply(convert)
movies['keywords']=movies['keywords'].apply(convert)


def convert_cast(obj):
    l=[]
    for i in ast.literal_eval(obj)[:3]:
            l.append(i['name'])
    return l

def convert_crew(obj):
    l=[]
    for i in ast.literal_eval(obj):
        if i['job']=='Director':
            l.append(i['name'])
            break
    return l

movies['cast']=movies['cast'].apply(convert_cast)
movies['crew']=movies['crew'].apply(convert_crew)
movies['overview']=movies['overview'].apply(lambda x:x.split())
movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])


movies['tags']=movies['overview']+movies['genres']+movies['keywords']+movies['cast']+movies['crew']

movies=movies[['movie_id','title','tags']]
movies['tags']=movies['tags'].apply(lambda x:" ".join(x))
movies['tags']=movies['tags'].apply(lambda x:x.lower())

import nltk
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()

def stem(text):
    y=[]
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)
movies['tags']=movies['tags'].apply(stem)

from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words='english')
vectors=cv.fit_transform(movies['tags']).toarray()

from sklearn.metrics.pairwise import cosine_similarity
cosine_sim=cosine_similarity(vectors)

def recommend(movie):
    idx=movies[movies['title']==movie].index[0]
    dist=cosine_sim[idx]
    movies_list=sorted(list(enumerate(dist)),reverse=True,key=lambda x:x[1])[1:6]
    for i in movies_list:
        print(movies.iloc[i[0]].title)

import pickle
pickle.dump(movies.to_dict('records'), open('movie_dict.pkl','wb'))
pickle.dump(cosine_sim, open('cosine_sim.pkl','wb'))    