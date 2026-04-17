import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/student_data.csv")

print("First 5 rows:")
print(df.head())
print()

print("Shape of dataset:")
print(df.shape)
print()

print("Column names:")
print(df.columns)
print()

print("Dataset info:")
print(df.info())
print()

print("Summary statistics:")
print(df.describe())
print()

# Features
X = df[["Hours_Studied", "Attendance", "Previous_Score"]]

# Target
y = df["Final_Score"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
print()

print("First 3 rows of X_test:")
print(X_test.head(3))
print()

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

print("Predictions:")
print(y_pred)
print()

print("Actual values:")
print(y_test.values)
print()

print("Prediction vs Actual:")
comparison_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred.round(2)
})
print(comparison_df)
print()

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("MODEL EVALUATION")
print("----------------")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))
print()

print("Average prediction error in marks:", round(mae, 2))

# Save model
joblib.dump(model, "models/student_score_model.pkl")
print("Model saved successfully.")
print()

# Save metrics to text file
with open("outputs/metrics.txt", "w") as file:
    file.write("MODEL EVALUATION\n")
    file.write("----------------\n")
    file.write(f"MAE: {round(mae, 2)}\n")
    file.write(f"MSE: {round(mse, 2)}\n")
    file.write(f"RMSE: {round(rmse, 2)}\n")
    file.write(f"R2 Score: {round(r2, 2)}\n")

print("Metrics saved successfully.")
print()

# Save predictions to CSV
comparison_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred.round(2)
})

comparison_df.to_csv("outputs/predictions.csv", index=False)
print("Predictions saved successfully.")
print()

# Load model and make custom prediction
loaded_model = joblib.load("models/student_score_model.pkl")

new_student = [[6, 88, 77]]
predicted_score = loaded_model.predict(new_student)

print("Custom Prediction")
print("-----------------")
print("Input: Hours_Studied=6, Attendance=88, Previous_Score=77")
print("Predicted Final Score:", round(predicted_score[0], 2))