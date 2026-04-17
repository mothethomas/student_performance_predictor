# Student Performance Predictor

A beginner-friendly machine learning project that predicts a student's final score based on study hours, attendance, and previous score.

## What this project does

This project:
- reads student data from a CSV file
- prepares features and target
- splits data into training and testing sets
- trains a Linear Regression model
- makes predictions on test data
- evaluates the model using standard regression metrics
- saves the trained model
- saves evaluation metrics and prediction outputs

## Features

- CSV data loading with pandas
- Train/test split using scikit-learn
- Linear Regression model training
- Prediction on unseen test data
- Evaluation using:
  - MAE
  - MSE
  - RMSE
  - R2 Score
- Save trained model using joblib
- Save metrics to `metrics.txt`
- Save predictions to `predictions.csv`

## Project Structure

```bash
student_performance_predictor/
├── data/
│   └── student_data.csv
├── models/
│   └── student_score_model.pkl
├── outputs/
│   ├── metrics.txt
│   └── predictions.csv
├── src/
│   └── train.py
├── README.md
├── requirements.txt
└── .gitignore