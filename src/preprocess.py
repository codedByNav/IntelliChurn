import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(input_path, output_path):
    # Load dataset
    df = pd.read_csv(input_path)

    print("🔍 Original Data Loaded")
    print(df.head())

    # Drop customerID (not useful for ML)
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    # Convert all categorical columns using LabelEncoder
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col])

    # Fill missing values with median
    df = df.fillna(df.median())

    # Save processed data
    df.to_csv(output_path, index=False)

    print("✅ Preprocessing complete!")
    print(f"Processed file saved to: {output_path}")

# Run the function directly (optional)
if __name__ == "__main__":
    preprocess_data("data/churn_data.csv", "data/processed_churn.csv")
