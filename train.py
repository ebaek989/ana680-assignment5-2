import argparse
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def main():
    parser = argparse.ArgumentParser()

    # Hyperparameters
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    # SageMaker input/output directories
    parser.add_argument(
        "--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN")
    )
    parser.add_argument(
        "--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR")
    )

    # 🔑 IMPORTANT: ignore any unknown args (e.g., Jupyter's -f)
    args, _ = parser.parse_known_args()

    # --- Load training data ---
    files = [f for f in os.listdir(args.train) if f.endswith(".csv")]
    if not files:
        raise ValueError("No CSV files found in train channel")
    data_path = os.path.join(args.train, files[0])

    df = pd.read_csv(data_path)

    X = df.drop("quality", axis=1)
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, preds)
    r2  = r2_score(y_test, preds)

    print("=== Training Metrics (Q2-B Custom Container) ===")
    print(f"MSE: {mse:.4f}")
    print(f"R^2: {r2:.4f}")

    model_obj = {"model": model, "scaler": scaler}
    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model_obj, os.path.join(args.model_dir, "model.joblib"))
    print("Model saved to", os.path.join(args.model_dir, "model.joblib"))


if __name__ == "__main__":
    main()
