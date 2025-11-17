"""
Simple test script to load and use the trained XGBoost model
"""

import pickle
import pandas as pd
import numpy as np

print("="*80)
print("LOADING AND TESTING THE TRAINED MODEL")
print("="*80)

# Load the model
try:
    model = pickle.load(open('best_xgboost_model.pkl', 'rb'))
    print("\nOK: Model loaded successfully!")
    print(f"Model type: {type(model)}")
    print(f"Parameters: {model.get_params()}")
except FileNotFoundError:
    print("\nERROR: Model file not found!")
    print("Run tune_xgboost_optuna.py first to generate the model.")
    exit(1)

# Load the metrics
try:
    import json
    with open('model_metrics_tuned.json', 'r') as f:
        metrics = json.load(f)
    
    print("\n" + "="*80)
    print("MODEL PERFORMANCE METRICS")
    print("="*80)
    print(f"\nTraining Set:")
    print(f"  ROC-AUC: {metrics['train_metrics']['roc_auc']:.4f}")
    print(f"  Recall:  {metrics['train_metrics']['recall']:.4f}")
    print(f"  Accuracy: {metrics['train_metrics']['accuracy']:.4f}")
    
    print(f"\nTest Set:")
    print(f"  ROC-AUC: {metrics['test_metrics']['roc_auc']:.4f}")
    print(f"  Recall:  {metrics['test_metrics']['recall']:.4f}")
    print(f"  Accuracy: {metrics['test_metrics']['accuracy']:.4f}")
except:
    print("\nWARNING: Could not load metrics file")

# Show how to use the model
print("\n" + "="*80)
print("HOW TO USE THE MODEL")
print("="*80)
print("""
Example code:

    import pickle
    model = pickle.load(open('best_xgboost_model.pkl', 'rb'))
    
    # For a single prediction, you need 13 features
    # (same features as training data)
    features = [[
        1,     # num_passengers
        0,     # sales_channel (encoded)
        2,     # trip_type (encoded)
        50,    # purchase_lead
        20,    # length_of_stay
        15,    # flight_hour
        3,     # flight_day (encoded)
        150,   # route (encoded)
        25,    # booking_origin (encoded)
        1,     # wants_extra_baggage
        0,     # wants_preferred_seat
        1,     # wants_in_flight_meals
        5.5    # flight_duration
    ]]
    
    # Make prediction
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0, 1]
    
    print(f"Will complete: {prediction[0]}")
    print(f"Probability: {probability:.2%}")
""")

# Display feature importance
print("\n" + "="*80)
print("TOP 5 MOST IMPORTANT FEATURES")
print("="*80)
importance = model.feature_importances_
feature_names = [
    'num_passengers', 'sales_channel', 'trip_type', 'purchase_lead',
    'length_of_stay', 'flight_hour', 'flight_day', 'route',
    'booking_origin', 'wants_extra_baggage', 'wants_preferred_seat',
    'wants_in_flight_meals', 'flight_duration'
]

feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': importance
}).sort_values('importance', ascending=False)

print(feature_importance.head(5).to_string(index=False))

print("\n" + "="*80)
print("READY TO USE!")
print("="*80)
print("\nThe model is saved in: best_xgboost_model.pkl")
print("You can now integrate this into your booking system.")
print("\nFor more details, check: HYPERPARAMETER_TUNING_SUMMARY.md")
print("="*80)

