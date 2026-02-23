import joblib
import numpy as np
import pandas as pd

# Load saved models and feature names
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")

def predict_fraud(features):
    """
    Predict fraud for a transaction.
    
    Args:
        features (dict): Dictionary containing transaction features
    
    Returns:
        tuple: (prediction, probability)
    """
    # Create a DataFrame with all features initialized to 0
    feature_dict = {
        'step': features.get('step', 1),
        'amount': features.get('amount', 0),
        'oldbalanceOrg': features.get('oldbalanceOrg', 0),
        'newbalanceOrig': features.get('newbalanceOrig', 0),
        'oldbalanceDest': features.get('oldbalanceDest', 0),
        'newbalanceDest': features.get('newbalanceDest', 0),
        'type_CASH_OUT': 0,
        'type_DEBIT': 0,
        'type_PAYMENT': 0,
        'type_TRANSFER': 0
    }
    
    # Set the appropriate transaction type to 1 (one-hot encoding)
    transaction_type = features.get('type', 'CASH_IN')
    if transaction_type != 'CASH_IN':  # CASH_IN is the dropped category
        type_col = f'type_{transaction_type}'
        if type_col in feature_dict:
            feature_dict[type_col] = 1
    
    # Create DataFrame and ensure correct column order
    df = pd.DataFrame([feature_dict])
    df = df[feature_names]  # Reorder columns to match training
    
    # Scale features
    features_scaled = scaler.transform(df)

    # Make prediction
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    return prediction, probability
