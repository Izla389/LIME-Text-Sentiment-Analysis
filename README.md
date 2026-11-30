# Explainable Movie Review Sentiment Analysis Using LIME

## Project Information

- Module: IT4122 - Data Science
- Assignment: Individual Self-Learning Project
- Project Number: 08
- Topic: LIME for Text
- Category: Explainability and Fairness

## Project Overview

This project develops an explainable machine learning
system for movie review sentiment classification.

The system predicts positive or negative sentiment
and uses LIME to identify influential words.

## Dataset

IMDb Dataset of 50K Movie Reviews.

- Original records: 50,000
- Cleaned records: 49,578
- Training records: 39,662
- Testing records: 9,916

Dataset source:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

## Technologies

- Python
- Jupyter Notebook
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- LIME
- Streamlit
- Joblib

## Project Methodology

1. Problem Understanding
2. Data Acquisition
3. Data Preparation
4. Exploratory Data Analysis
5. Feature Engineering
6. Machine Learning
7. Model Evaluation and Explainability
8. Deployment
9. Documentation

## Machine Learning Models

- Dummy Classifier
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM

## Final Model

Logistic Regression with TF-IDF features.

Best hyperparameter: C = 5.0

## Model Performance

| Metric | Result |
|---|---|
| Accuracy | 90.60% |
| Precision | 89.98% |
| Recall | 91.46% |
| F1-score | 90.71% |
| ROC-AUC | 96.89% |

## Application Features

- Custom movie review input
- Positive and negative sentiment prediction
- Prediction probabilities
- Interactive LIME explanations
- Word contribution visualization
- Downloadable HTML explanations
- Model performance dashboard

## Error Analysis

Ten incorrectly classified reviews were investigated
using LIME explanations.

Identified challenges include mixed sentiment,
sarcasm, negation and contextual misunderstanding.

## Installation

Install dependencies:

    pip install -r requirements.txt

Run the application:

    python -m streamlit run app.py

## Limitations

- Limited understanding of sarcasm and irony.
- Difficulty interpreting complex negation.
- LIME explanations are local approximations.
- The model is trained on English movie reviews.

## Future Improvements

- Contextual language models.
- Improved negation handling.
- Explanation stability testing.
- Model performance monitoring.

## Project Status

Local application development and testing completed.
Online deployment pending.
