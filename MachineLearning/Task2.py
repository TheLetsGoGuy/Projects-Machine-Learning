import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np

# Load the dataset
df = pd.read_csv('Dataset.csv')
print("Columns in dataset:", df.columns.tolist())

# Fill missing values
df['Cuisines'] = df['Cuisines'].fillna('')
df['Aggregate rating'] = df['Aggregate rating'].fillna(df['Aggregate rating'].mean())

# Check for 'Price range'
if 'Price range' in df.columns:
    df['Price range'] = df['Price range'].fillna(df['Price range'].mode()[0])
else:
    print("Warning: 'Price range' not found. Using default value 2.")
    df['Price range'] = 2

# TF-IDF for cuisines
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['Cuisines'])

# Normalize Price range and Aggregate rating
scaler = MinMaxScaler()
numerical = scaler.fit_transform(df[['Price range', 'Aggregate rating']])
numerical_df = pd.DataFrame(numerical, columns=['price_range_scaled', 'rating_scaled'])

# Combine all features
features = np.hstack((numerical_df.values, tfidf_matrix.toarray()))

# User preferences (adjust this for testing)
user_pref = {
    'Cuisines': 'Chinese',
    'Price range': 1,
    'Aggregate rating': 4.5
}

# Create user vector
user_cuisine = tfidf.transform([user_pref['Cuisines']])
user_num = scaler.transform([[user_pref['Price range'], user_pref['Aggregate rating']]])
user_vector = np.hstack((user_num, user_cuisine.toarray()))

# Compute cosine similarity
sim_scores = cosine_similarity(user_vector, features)
top_indices = sim_scores[0].argsort()[-5:][::-1]

# Display top 5 recommendations
print("\nTop 5 Restaurant Recommendations:\n")
for i, idx in enumerate(top_indices):
    print(f"{i+1}. {df.iloc[idx]['Restaurant Name']} | Cuisine: {df.iloc[idx]['Cuisines']} | "
          f"Price Range: {df.iloc[idx]['Price range']} | Rating: {df.iloc[idx]['Aggregate rating']:.1f}")