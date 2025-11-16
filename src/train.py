import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model():
    # Load processed data
    df = pd.read_csv("data/processed_churn.csv")

    print("📥 Processed data loaded.")
    print(df.head())

    # Features & Target
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("📊 Training the RandomForest model...")

    # Train model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Save the trained model
    joblib.dump(model, "models/model.pkl")

    print("✅ Model training complete!")
    print("📁 Saved model to: models/model.pkl")

if __name__ == "__main__":
    train_model()
