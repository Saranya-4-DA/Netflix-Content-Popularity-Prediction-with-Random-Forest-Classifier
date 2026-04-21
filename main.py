# 🔹 1. Import Libraries
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 🔹 2. Load Dataset
df = pd.read_csv("netflix_titles.csv")


# 🔹 3. Handle Missing Values
df.fillna("Unknown", inplace=True)


# 🔹 4. Convert Duration to Numeric
df['duration'] = df['duration'].str.extract('(\d+)').astype(float)


# 🔹 5. Extract Primary Genre
df['genre'] = df['listed_in'].apply(lambda x: x.split(',')[0])


# 🔹 6. Create Target Variable (Popularity)
popular_ratings = ['TV-MA', 'TV-14', 'R', 'PG-13']
df['popular'] = df['rating'].apply(lambda x: 1 if x in popular_ratings else 0)


# 🔹 7. Encode Categorical Features
le_genre = LabelEncoder()
df['genre_encoded'] = le_genre.fit_transform(df['genre'])

le_country = LabelEncoder()
df['country_encoded'] = le_country.fit_transform(df['country'])


# 🔹 8. Select Features (Avoid Data Leakage: do NOT include rating)
X = df[['genre_encoded', 'release_year', 'duration', 'country_encoded']]
y = df['popular']


# 🔹 9. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 🔹 10. Train Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# 🔹 11. Predictions
y_pred = model.predict(X_test)


# 🔹 12. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# 🔹 13. Feature Importance
import matplotlib.pyplot as plt

features = X.columns
importances = model.feature_importances_

plt.bar(features, importances)
plt.title("Feature Importance")
plt.show()
