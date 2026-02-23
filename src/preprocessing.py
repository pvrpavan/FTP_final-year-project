import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path, sample_size=100_000):
    # Load data
    df = pd.read_csv(path)

    # Stratified sampling (100k)
    df, _ = train_test_split(
        df,
        train_size=sample_size,
        stratify=df['isFraud'],
        random_state=42
    )

    # Drop non-informative columns
    drop_cols = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # One-hot encode transaction type
    df = pd.get_dummies(df, columns=['type'], drop_first=True)

    # Split features & target
    X = df.drop('isFraud', axis=1)
    y = df['isFraud']

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, X.columns
