# retrain.py

from data_loader import load_data
from preprocessing import preprocess_and_split
from train_models import train_models
from evaluate_models import evaluate_models

import mlflow

if __name__ == "__main__":
    # 🔁 Path to your new dataset
    new_data_path = "data/new_heart_data.csv"

    # 🎯 Set MLflow experiment (just sets the context)
    mlflow.set_experiment("HeartDiseasePrediction")

    # 🚀 Load new data
    df = load_data(new_data_path)
    print("\n📄 First 5 rows of new data:")
    print(df.head())

    # 🧹 Preprocess and split
    X_train, X_test, y_train, y_test, features, scaler = preprocess_and_split(new_data_path)

    # ✅ Print info
    print(f"\n✅ Final Split:")
    print(f"🔹 Training Samples: {X_train.shape[0]}")
    print(f"🔹 Testing Samples: {X_test.shape[0]}")
    print(f"📌 Features Used: {features}")

    # 🏋️ Retrain models
    print("🏋️ Training on new data...")
    train_models(X_train, y_train)

    # 📈 Evaluate
    print("📈 Evaluating models...")
    results = evaluate_models(X_test, y_test)

    print("\n✅ Retraining complete using new data.")
