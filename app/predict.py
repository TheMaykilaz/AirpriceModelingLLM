"""
Prediction endpoint for FastAPI
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.models import InferenceInput, Prediction
from app.schemas import PredictionRequest, PredictionResponse
import pandas as pd
import pickle
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

router = APIRouter(tags=["prediction"])


def load_model():
    """Load the trained model and label encoders"""
    model_path = Path("models/best_xgboost_model.pkl")
    encoders_path = Path("models/label_encoders.pkl")
    
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Please train the model first using /train-model endpoint.")
    
    if not encoders_path.exists():
        raise FileNotFoundError("Label encoders not found. Please train the model first using /train-model endpoint.")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(encoders_path, 'rb') as f:
        label_encoders = pickle.load(f)
    
    return model, label_encoders


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, db: Session = Depends(get_db)):
    """
    Make a prediction for a single booking.
    
    - Accepts booking features as JSON
    - Stores input in inference_inputs table
    - Returns prediction and probability
    - Stores prediction in predictions table with source="inference"
    """
    try:
        # Load model and encoders
        model, label_encoders = load_model()
        
        # Store input in inference_inputs table
        inference_input = InferenceInput(
            input_data=request.dict()
        )
        db.add(inference_input)
        db.flush()  # Get the ID without committing
        
        # Convert request to DataFrame
        input_dict = request.dict()
        df = pd.DataFrame([input_dict])
        
        # Preprocess features
        categorical_cols = ['sales_channel', 'trip_type', 'flight_day', 'route', 'booking_origin']
        
        for col in categorical_cols:
            if col in label_encoders:
                # Handle unseen categories
                value = str(df[col].iloc[0])
                known_classes = set(label_encoders[col].classes_)
                if value not in known_classes:
                    # Use first known class as default
                    value = label_encoders[col].classes_[0]
                df[col] = label_encoders[col].transform([value])[0]
        
        # Make prediction
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0, 1]
        
        # Store prediction in predictions table
        db_prediction = Prediction(
            feature_id=None,  # No feature_id for inference inputs
            prediction=int(prediction),
            probability=float(probability),
            source="inference",
            model_name="XGBoost"
        )
        db.add(db_prediction)
        db.commit()
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            model_name="XGBoost",
            inference_id=inference_input.id
        )
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error making prediction: {str(e)}")

