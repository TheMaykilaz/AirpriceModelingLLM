# How to Run the XGBoost Hyperparameter Tuning

## Quick Start

The tuning has already been completed! Here's what you have:

### Files Ready to Use:
- ✅ `best_xgboost_model.pkl` - The trained model
- ✅ `predictions_tuned_xgboost.csv` - Predictions for database
- ✅ `model_metrics_tuned.json` - Model metrics

## If You Want to Re-run the Tuning

### Option 1: Run the Tuning Script (Already Done)
```bash
.venv/Scripts/python.exe tune_xgboost_optuna.py
```

This will:
- Load the data
- Preprocess features
- Apply SMOTE for class balancing
- Run 20 trials with Optuna
- Save the best model
- Generate predictions and metrics

**Runtime**: ~2-3 minutes

### Option 2: Run the Original Script (No Tuning)
```bash
.venv/Scripts/python.exe booking_model.py
```

This will:
- Train 3 models (Logistic Regression, Random Forest, XGBoost)
- Compare them
- Generate predictions
- Save metrics

**Runtime**: ~1 minute

---

## How to Use the Saved Model

### 1. Load the Model
```python
import pickle
import pandas as pd

# Load the trained model
model = pickle.load(open('best_xgboost_model.pkl', 'rb'))
print("Model loaded successfully!")
```

### 2. Make Predictions on New Data
```python
# Example: Load new booking data
new_bookings = pd.read_csv('new_bookings.csv')

# Preprocess (same as training)
# ... apply same encoding, scaling etc ...

# Make predictions
predictions = model.predict(new_bookings)
probabilities = model.predict_proba(new_bookings)[:, 1]

# Save results
results = pd.DataFrame({
    'booking_id': new_bookings.index,
    'prediction': predictions,
    'completion_probability': probabilities
})
results.to_csv('new_predictions.csv', index=False)
```

---

## Check Current Results

View the metrics:
```bash
type model_metrics_tuned.json
```

View predictions:
```bash
type predictions_tuned_xgboost.csv | more
```

---

## Files Created

| File | Description | Status |
|------|-------------|--------|
| `best_xgboost_model.pkl` | Trained XGBoost model | ✅ Ready |
| `predictions_tuned_xgboost.csv` | All predictions | ✅ Ready |
| `model_metrics_tuned.json` | Model performance metrics | ✅ Ready |
| `HYPERPARAMETER_TUNING_SUMMARY.md` | Complete summary | ✅ Ready |

---

## What Was Achieved

✅ **Tuned model with ROC-AUC: 0.76**  
✅ **Recall: 61.1%** (catches at-risk bookings)  
✅ **Balanced classes with SMOTE**  
✅ **Model saved and ready for use**

---

## Next Steps

1. **Use the model**:
   ```python
   import pickle
   model = pickle.load(open('best_xgboost_model.pkl', 'rb'))
   ```

2. **Upload predictions to database**:
   - Use `predictions_tuned_xgboost.csv`
   - Insert into your predictions table

3. **Monitor metrics**:
   - Track recall (target: >60%)
   - Track ROC-AUC (target: >0.75)
   - Retrain if metrics drop

---

## Quick Example

```python
# Load model
import pickle
model = pickle.load(open('best_xgboost_model.pkl', 'rb'))

# Example features (one booking)
features = [[
    1,        # num_passengers
    0,        # sales_channel (encoded)
    2,        # trip_type (encoded)
    50,       # purchase_lead
    20,       # length_of_stay
    15,       # flight_hour
    3,        # flight_day (encoded)
    150,      # route (encoded)
    25,       # booking_origin (encoded)
    1,        # wants_extra_baggage
    0,        # wants_preferred_seat
    1,        # wants_in_flight_meals
    5.5       # flight_duration
]]

# Make prediction
will_complete = model.predict(features)[0]
probability = model.predict_proba(features)[0, 1]

print(f"Booking will complete: {will_complete}")
print(f"Completion probability: {probability:.2%}")
```

---

## Need Help?

1. Check `HYPERPARAMETER_TUNING_SUMMARY.md` for detailed results
2. Check `LAB_REPORT.md` for the original analysis
3. Check `README.md` for project overview

