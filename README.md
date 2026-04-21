📺 Netflix Content Popularity Prediction

🔷 Overview
This project builds a machine learning classification model to predict whether a Netflix movie or TV show is popular or not using content metadata.
It demonstrates how structured data can be used to approximate content success in streaming platforms.

🔷 Problem Statement
Streaming platforms need to identify high-performing content for better:
Content selection
Promotion strategies
User engagement
This project predicts content popularity using metadata features.

🔷 Dataset
Source: Kaggle Netflix Titles Dataset
Features include:
listed_in (Genre)
release_year
duration
country
rating

🔷 Project Pipeline
🔹 Data Preprocessing
      Handled missing values using fillna()
     Converted duration using str.extract()
     Extracted primary genre from listed_in
🔹 Feature Engineering
     Selected key features:
     Genre
     Release Year
     Duration
     Country
Applied Label Encoding
🔹 Target Variable
Created binary label:
1 (Popular): TV-MA, TV-14, R, PG-13
0 (Not Popular): Others
Used rating as a proxy due to lack of user engagement data

🔹 Model
Random Forest Classifier
Ensemble of decision trees
Uses Gini impurity for splitting
Final prediction via majority voting
🔹 Evaluation
   Accuracy
   Precision
   Recall
   F1-score

🔷 Results
Achieved ~80% accuracy on test data
Key influential features:
Genre
Release Year
