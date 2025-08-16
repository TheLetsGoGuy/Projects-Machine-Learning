import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb

# Set style for visualizations
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load the dataset
try:
    df = pd.read_csv('Dataset.csv')
    print("Dataset loaded successfully with shape:", df.shape)
except FileNotFoundError:
    print("Error: Dataset file not found. Please check the file path.")
    exit()

# Clean column names
df.columns = df.columns.str.strip()
df.rename(columns=lambda x: x.strip(), inplace=True)

# Target variable
target_column = 'Aggregate rating'
if target_column not in df.columns:
    raise ValueError(f"Column '{target_column}' not found in dataset.")

# Display basic info
print("\n=== Initial Data Overview ===")
print(df.info())
print("\nMissing values per column:")
print(df.isna().sum())

# Feature Engineering Section ==============================================

# 1. Create new features from existing data
print("\n=== Feature Engineering ===")

# Extract features from 'Cuisines'
df['Cuisine Count'] = df['Cuisines'].str.split(',').apply(lambda x: len(x) if isinstance(x, list) else 0)

# Create price range indicator (assuming 'Average Cost for two' exists)
if 'Average Cost for two' in df.columns:
    df['Price Category'] = pd.cut(df['Average Cost for two'],
                                bins=[0, 300, 700, np.inf],
                                labels=['Budget', 'Mid-range', 'Luxury'],
                                right=False)

# Extract features from dates (if available)
date_cols = [col for col in df.columns if 'date' in col.lower()]
for col in date_cols:
    try:
        df[col] = pd.to_datetime(df[col])
        df[f'{col}_year'] = df[col].dt.year
        df[f'{col}_month'] = df[col].dt.month
        df[f'{col}_day'] = df[col].dt.day
    except:
        pass

# Create popularity indicator (if votes exist)
if 'Votes' in df.columns:
    df['Popularity'] = pd.qcut(df['Votes'], q=4, labels=['Low', 'Medium', 'High', 'Very High'])

print("Added new features:", [col for col in df.columns if col not in pd.read_csv('Dataset.csv').columns])

# Data Cleaning Section ===================================================

# Drop irrelevant columns
drop_cols = ['Restaurant ID', 'Restaurant Name', 'Address', 'Locality', 
             'Locality Verbose', 'Rating color', 'Rating text']
df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True, errors='ignore')

# Handle missing values
print("\n=== Handling Missing Values ===")

# For categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if df[col].isna().sum() > 0:
        print(f"Imputing missing values in {col}")
        df[col] = df[col].fillna('Unknown')

# For numerical columns
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    if df[col].isna().sum() > 0:
        print(f"Imputing missing values in {col}")
        df[col] = df[col].fillna(df[col].median())

# Data Visualization Section =============================================

print("\n=== Exploratory Data Analysis ===")

# Target variable distribution
plt.figure(figsize=(10, 6))
sns.histplot(df[target_column], kde=True, bins=30)
plt.title('Distribution of Aggregate Ratings')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.show()

# Correlation matrix (for numerical features)
if len(num_cols) > 1:
    plt.figure(figsize=(12, 8))
    corr_matrix = df[num_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Matrix of Numerical Features')
    plt.show()

# Top cuisines analysis
if 'Cuisines' in df.columns:
    top_cuisines = df['Cuisines'].str.split(',', expand=True).stack().value_counts().head(15)
    plt.figure(figsize=(12, 6))
    top_cuisines.plot(kind='barh')
    plt.title('Top 15 Most Common Cuisines')
    plt.xlabel('Count')
    plt.ylabel('Cuisine')
    plt.show()

# Modeling Section =======================================================

print("\n=== Modeling Preparation ===")

# Separate features and target
X = df.drop(columns=[target_column])
y = df[target_column]

# Identify categorical and numerical columns
cat_cols = X.select_dtypes(include=['object', 'category']).columns
num_cols = X.select_dtypes(include=[np.number]).columns

# Preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)])

# Feature selection and model pipeline
base_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('feature_selection', SelectFromModel(RandomForestRegressor(n_estimators=100, random_state=42))),
    ('pca', PCA(n_components=0.95))  # Keep 95% of variance
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Selection ========================================================

print("\n=== Model Evaluation ===")

models = {
    'Random Forest': RandomForestRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'XGBoost': xgb.XGBRegressor(random_state=42),
    'LightGBM': lgb.LGBMRegressor(random_state=42),
    'Decision Tree': DecisionTreeRegressor(random_state=42)
}

results = {}
for name, model in models.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
    
    print(f"\n{name} Performance:")
    print(f"- MSE: {mse:.4f}")
    print(f"- RMSE: {rmse:.4f}")
    print(f"- MAE: {mae:.4f}")
    print(f"- R2: {r2:.4f}")

# Model Comparison Visualization
results_df = pd.DataFrame(results).T
results_df.sort_values(by='R2', ascending=False, inplace=True)

plt.figure(figsize=(12, 6))
sns.barplot(x=results_df.index, y='R2', data=results_df, palette='viridis')
plt.title('Model Comparison by R-squared Score')
plt.ylim(0, 1)
plt.ylabel('R-squared Score')
plt.xticks(rotation=45)
plt.show()

# Hyperparameter Tuning for Best Model ===================================

print("\n=== Hyperparameter Tuning ===")

# Select best model based on R2 score
best_model_name = results_df.index[0]
print(f"Selected {best_model_name} for hyperparameter tuning")

if best_model_name == 'Random Forest':
    param_grid = {
        'model__n_estimators': [100, 200],
        'model__max_depth': [None, 10, 20],
        'model__min_samples_split': [2, 5]
    }
elif best_model_name == 'Gradient Boosting':
    param_grid = {
        'model__n_estimators': [100, 200],
        'model__learning_rate': [0.05, 0.1],
        'model__max_depth': [3, 5]
    }
elif best_model_name in ['XGBoost', 'LightGBM']:
    param_grid = {
        'model__n_estimators': [100, 200],
        'model__learning_rate': [0.05, 0.1],
        'model__max_depth': [3, 6]
    }
else:
    param_grid = {
        'model__max_depth': [None, 5, 10],
        'model__min_samples_split': [2, 5, 10]
    }

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', models[best_model_name])
])

grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best R2 score: {grid_search.best_score_:.4f}")

# Final Evaluation =======================================================

print("\n=== Final Model Evaluation ===")

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

final_mse = mean_squared_error(y_test, y_pred)
final_rmse = np.sqrt(final_mse)
final_mae = mean_absolute_error(y_test, y_pred)
final_r2 = r2_score(y_test, y_pred)

print(f"Final Model Performance:")
print(f"- MSE: {final_mse:.4f}")
print(f"- RMSE: {final_rmse:.4f}")
print(f"- MAE: {final_mae:.4f}")
print(f"- R2: {final_r2:.4f}")

# Feature Importance Analysis ============================================

print("\n=== Feature Importance Analysis ===")

# Get feature names after preprocessing
try:
    # For one-hot encoded features
    ohe_feature_names = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols)
    all_feature_names = np.concatenate([num_cols, ohe_feature_names])
    
    # Get feature importances
    if hasattr(best_model.named_steps['model'], 'feature_importances_'):
        importances = best_model.named_steps['model'].feature_importances_
        feature_imp_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances})
        feature_imp_df = feature_imp_df.sort_values(by='Importance', ascending=False).head(20)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Importance', y='Feature', data=feature_imp_df, palette='viridis')
        plt.title('Top 20 Most Important Features')
        plt.tight_layout()
        plt.show()
        
        print("\nTop 10 most important features:")
        print(feature_imp_df.head(10))
    else:
        print("Selected model doesn't support feature importance analysis.")
except Exception as e:
    print(f"Could not generate feature importance plot: {str(e)}")

# Residual Analysis ======================================================

print("\n=== Residual Analysis ===")

residuals = y_test - y_pred

plt.figure(figsize=(12, 6))
sns.scatterplot(x=y_pred, y=residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Residuals vs Predicted Values')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.show()

plt.figure(figsize=(12, 6))
sns.histplot(residuals, kde=True, bins=30)
plt.title('Distribution of Residuals')
plt.xlabel('Residuals')
plt.show()