"""
Example: How to load and use the trained XGBoost model
"""

import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load the trained model
print("Loading model...")
model = pickle.load(open('best_xgboost_model.pkl', 'rb'))
print("Model loaded successfully!")

# Load your data (same preprocessing as training)
# IMPORTANT: You need to apply the same preprocessing steps!
def preprocess_new_data(df):
    """Preprocess data the same way as during training"""
    data = df.copy()
    
    # Encode categorical variables
    categorical_cols = ['sales_channel', 'trip_type', 'flight_day', 'route', 'booking_origin']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        # You need to use the same encodings as training
        # For production, save the label encoders and load them here
        le.fit_transform(data[col])
    
    return data

# Example usage:
# Load new data
# new_data = pd.read_csv('new_bookings.csv')
# new_data_processed = preprocess_new_data(new_data)

# Make predictions
# predictions = model.predict(new_data_processed)
# probabilities = model.predict_proba(new_data_processed)[:, 1]

# Create results DataFrame
# results = pd.DataFrame({
#     'booking_id': new_data.index,
#     'prediction': predictions,
#     'completion_probability': probabilities
# })

# Save results
# results.to_csv('predictions_new.csv', index=False)

print("\nExample usage shown above.")
print("\nTo make predictions on new data:")
print("  1. Load and preprocess your data (same steps as training)")
print("  2. Use model.predict(X) for predictions")
print("  3. Use model.predict_proba(X)[:, 1] for probabilities")

