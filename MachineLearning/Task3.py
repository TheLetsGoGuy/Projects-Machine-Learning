import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MultiLabelBinarizer, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.exceptions import UndefinedMetricWarning
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress UndefinedMetricWarning
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# Load the dataset
try:
    data = pd.read_csv('Dataset.csv')
except FileNotFoundError:
    print("Please ensure the dataset file exists and is named correctly.")
    exit()

# --------------------------------------------------
# COMMON PREPROCESSING
# --------------------------------------------------
print("\nStep 1: Data Preprocessing")

# Handle missing values
data['Cuisines'] = data['Cuisines'].fillna('Unknown')

# Identify feature types
numeric_features = [
    'Average Cost for two',
    'Price range',
    'Aggregate rating',
    'Votes',
    'Longitude',
    'Latitude'
]

categorical_features = [
    'Has Table booking',
    'Has Online delivery',
    'Is delivering now',
    'Switch to order menu',
    'Rating color',
    'Rating text'
]

# --------------------------------------------------
# APPROACH 1: SINGLE-LABEL CLASSIFICATION (IMPROVED)
# --------------------------------------------------
print("\nAPPROACH 1: Single-Label Classification (Improved)")

# Create primary cuisine label
data['Primary_Cuisine'] = data['Cuisines'].str.split(',').str[0].str.strip()

# Filter rare cuisines - increased minimum samples to 20 for better performance
min_samples = 20
cuisine_counts = data['Primary_Cuisine'].value_counts()
valid_cuisines = cuisine_counts[cuisine_counts >= min_samples].index
data_filtered = data[data['Primary_Cuisine'].isin(valid_cuisines)]

# Encode target
label_encoder = LabelEncoder()
y_single = label_encoder.fit_transform(data_filtered['Primary_Cuisine'])

# Create preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Split data
X = data_filtered[numeric_features + categorical_features]
X_train, X_test, y_train, y_test = train_test_split(
    X, y_single, test_size=0.3, random_state=42, stratify=y_single
)

# Train and evaluate
print(f"\nTraining on {len(label_encoder.classes_)} cuisines (with min {min_samples} samples each)")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(random_state=42, class_weight='balanced')
}

for name, model in models.items():
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    print(f"\n{name} Performance:")
    print(classification_report(
        y_test, y_pred, 
        target_names=label_encoder.classes_,
        zero_division=0  # Handle undefined metrics
    ))

# --------------------------------------------------
# APPROACH 2: MULTI-LABEL CLASSIFICATION (IMPROVED)
# --------------------------------------------------
print("\nAPPROACH 2: Multi-Label Classification (Improved)")

# Create multi-label encoding
data['Cuisine_List'] = data['Cuisines'].str.split(',').apply(
    lambda x: [item.strip() for item in x] if isinstance(x, list) else [x.strip()])

mlb = MultiLabelBinarizer()
cuisine_matrix = mlb.fit_transform(data['Cuisine_List'])

# Filter rare cuisines - increased minimum to 50 for better performance
min_restaurants = 50
cuisine_sums = cuisine_matrix.sum(axis=0)
common_indices = np.where(cuisine_sums >= min_restaurants)[0]
y_multi = cuisine_matrix[:, common_indices]
common_cuisines = mlb.classes_[common_indices]

# Split data
X_multi = data[numeric_features + categorical_features]
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
    X_multi, y_multi, test_size=0.3, random_state=42
)

# Train and evaluate
print(f"\nTraining on {len(common_cuisines)} cuisine labels (with min {min_restaurants} samples each)")

multi_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', MultiOutputClassifier(
        RandomForestClassifier(
            random_state=42,
            class_weight='balanced'
        ),
        n_jobs=-1
    ))
])

multi_pipeline.fit(X_train_multi, y_train_multi)
y_pred_multi = multi_pipeline.predict(X_test_multi)

# Evaluation for multi-label
print("\nMulti-label Classification Report (Top 20 Cuisines):")
for i, cuisine in enumerate(common_cuisines[:20]):  # Show only top 20 for readability
    print(f"\nCuisine: {cuisine}")
    print(classification_report(
        y_test_multi[:, i], 
        y_pred_multi[:, i],
        zero_division=0
    ))

# Calculate and display overall multi-label accuracy
multi_acc = []
for i in range(len(common_cuisines)):
    acc = accuracy_score(y_test_multi[:, i], y_pred_multi[:, i])
    multi_acc.append(acc)

print(f"\nAverage accuracy across all cuisine labels: {np.mean(multi_acc):.2f}")

# --------------------------------------------------
# VISUALIZATION (IMPROVED)
# --------------------------------------------------
# Single-label confusion matrix (top 20 cuisines only)
forest = RandomForestClassifier(random_state=42, class_weight='balanced')
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', forest)
])
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

# Plot top 20 cuisines only for readability
top_n = 20
plt.figure(figsize=(12, 10))
sns.heatmap(cm[:top_n, :top_n], annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_encoder.classes_[:top_n], 
            yticklabels=label_encoder.classes_[:top_n])
plt.title(f'Confusion Matrix (Top {top_n} Cuisines)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Multi-label accuracy per cuisine (top 20)
plt.figure(figsize=(10, 6))
plt.barh(common_cuisines[:20], multi_acc[:20])
plt.title('Multi-Label Accuracy (Top 20 Cuisines)')
plt.xlabel('Accuracy')
plt.xlim(0, 1)
plt.tight_layout()
plt.show()