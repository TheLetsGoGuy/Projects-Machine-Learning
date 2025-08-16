import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from fuzzywuzzy import process  # For fuzzy string matching

class RestaurantRecommender:
    def __init__(self, data_path='Dataset.csv'):
        self.df = self._load_and_preprocess_data(data_path)
        self._prepare_features()
        
    def _load_and_preprocess_data(self, data_path):
        """Load and preprocess the dataset"""
        df = pd.read_csv(data_path)
        
        # Data cleaning
        df['Cuisines'] = df['Cuisines'].fillna('Unknown').str.lower()
        df['Aggregate rating'] = df['Aggregate rating'].fillna(df['Aggregate rating'].median())
        
        # Handle price range
        if 'Price range' not in df.columns:
            print("Warning: 'Price range' not found. Using default value 2.")
            df['Price range'] = 2
        else:
            df['Price range'] = df['Price range'].fillna(df['Price range'].mode()[0])
        
        # Add additional useful columns if available
        if 'City' in df.columns:
            df['City'] = df['City'].fillna('Unknown')
        
        return df
    
    def _prepare_features(self):
        """Prepare feature matrices for recommendation"""
        # TF-IDF for cuisines with n-grams
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
        self.cuisine_matrix = self.tfidf.fit_transform(self.df['Cuisines'])
        
        # Normalize numerical features
        self.scaler = MinMaxScaler()
        self.numerical_matrix = self.scaler.fit_transform(
            self.df[['Price range', 'Aggregate rating']]
        )
        
    def get_cuisine_suggestions(self, input_cuisine, n=5):
        """Get similar cuisine suggestions using fuzzy matching"""
        all_cuisines = set()
        for cuisines in self.df['Cuisines']:
            all_cuisines.update(cuisines.split(', '))
            
        return process.extract(input_cuisine.lower(), all_cuisines, limit=n)
    
    def recommend(self, user_preferences, n=5, cuisine_weight=1.0, 
                  price_weight=0.7, rating_weight=1.3):
        """
        Get restaurant recommendations based on user preferences
        
        Args:
            user_preferences (dict): Dictionary containing:
                - 'Cuisines': str or list of str
                - 'Price range': int (1-4)
                - 'Aggregate rating': float (1-5)
            n (int): Number of recommendations to return
            cuisine_weight (float): Importance of cuisine match
            price_weight (float): Importance of price match
            rating_weight (float): Importance of rating match
            
        Returns:
            DataFrame with top recommendations
        """
        # Process user preferences
        if isinstance(user_preferences['Cuisines'], str):
            user_cuisine = user_preferences['Cuisines'].lower()
        else:
            user_cuisine = ', '.join([c.lower() for c in user_preferences['Cuisines']])
            
        user_price = user_preferences.get('Price range', 2)
        user_rating = user_preferences.get('Aggregate rating', 3.0)
        
        # Create user vector
        user_cuisine_vec = self.tfidf.transform([user_cuisine]) * cuisine_weight
        user_num_vec = self.scaler.transform([[user_price, user_rating]])
        user_num_vec[:, 0] *= price_weight  # Scale price importance
        user_num_vec[:, 1] *= rating_weight  # Scale rating importance
        
        # Combine all restaurant features with same weights
        restaurant_num = self.numerical_matrix.copy()
        restaurant_num[:, 0] *= price_weight
        restaurant_num[:, 1] *= rating_weight
        
        # Calculate similarities
        cuisine_sim = cosine_similarity(user_cuisine_vec, self.cuisine_matrix).flatten()
        num_sim = cosine_similarity(user_num_vec, restaurant_num).flatten()
        
        # Combine similarities (weighted average)
        total_sim = (cuisine_sim + num_sim) / 2
        
        # Get top recommendations
        top_indices = total_sim.argsort()[::-1][:n]
        
        # Prepare results
        results = self.df.iloc[top_indices].copy()
        results['Match Score'] = total_sim[top_indices]
        results = results[[
            'Restaurant Name', 'Cuisines', 'Price range', 'Aggregate rating', 
            'City', 'Match Score'
        ]].sort_values('Match Score', ascending=False)
        
        return results.reset_index(drop=True)

# Example usage
if __name__ == "__main__":
    recommender = RestaurantRecommender('Dataset.csv')
    
    # Get cuisine suggestions (helpful for user input)
    print("Cuisine suggestions for 'Chin':")
    print(recommender.get_cuisine_suggestions('Chin'))
    
    # Define user preferences
    user_pref = {
        'Cuisines': ['Chinese', 'Japanese'],  # Can accept multiple cuisines
        'Price range': 2,
        'Aggregate rating': 4.0
    }
    
    # Get recommendations
    print("\nTop 5 Restaurant Recommendations:")
    recommendations = recommender.recommend(
        user_pref, 
        n=5,
        cuisine_weight=1.2,  # Emphasize cuisine match more
        rating_weight=1.5   # Emphasize rating more
    )
    print(recommendations)