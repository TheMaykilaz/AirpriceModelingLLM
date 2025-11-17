"""
Training endpoint for FastAPI
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.models import Feature, Prediction
from app.schemas import TrainModelResponse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import pickle
import os
from pathlib import Path
from datetime import datetime

router = APIRouter(tags=["training"])


def preprocess_features(df, label_encoders=None, fit=True):
    """Preprocess features for model training"""
    data = df.copy()
    
    categorical_cols = ['sales_channel', 'trip_type', 'flight_day', 'route', 'booking_origin']
    
    if label_encoders is None:
        label_encoders = {}
    
    for col in categorical_cols:
        if fit:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le
        else:
            if col in label_encoders:
                # Handle unseen categories
                data[col] = data[col].astype(str)
                known_classes = set(label_encoders[col].classes_)
                data[col] = data[col].apply(lambda x: x if x in known_classes else label_encoders[col].classes_[0])
                data[col] = label_encoders[col].transform(data[col])
    
    return data, label_encoders


@router.post("/train-model", response_model=TrainModelResponse)
def train_model(db: Session = Depends(get_db)):
    """
    Train the model using all records from the features table.
    
    - Reads all records from features table
    - Splits data 90:10 (train:new_input)
    - Trains XGBoost model
    - Saves model to models/ directory
    - Adds predictions on train data to predictions table with source="train"
    """
    try:
        # Read all records from features table
        features = db.query(Feature).all()
        
        if len(features) == 0:
            raise HTTPException(
                status_code=400,
                detail="No features found in database. Please initialize the database first."
            )
        
        # Convert to DataFrame
        features_data = [f.to_dict() for f in features]
        df = pd.DataFrame(features_data)
        
        print(f"Loaded {len(df)} records from database")
        
        # Separate features and target
        X = df.drop('booking_complete', axis=1)
        y = df['booking_complete']
        
        # Preprocess features
        X_processed, label_encoders = preprocess_features(X, fit=True)
        
        # Split data 90:10 (train:new_input)
        X_train, X_new_input, y_train, y_new_input = train_test_split(
            X_processed, y,
            test_size=0.1,
            random_state=42,
            stratify=y
        )
        
        print(f"Train set: {len(X_train)} samples")
        print(f"New input set: {len(X_new_input)} samples")
        
        # Train XGBoost model
        print("Training XGBoost model...")
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        
        model = xgb.XGBClassifier(
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False,
            scale_pos_weight=scale_pos_weight
        )
        
        model.fit(X_train, y_train)
        
        # Make predictions on training data
        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        
        # Calculate metrics
        metrics = {
            "accuracy": float(accuracy_score(y_train, y_train_pred)),
            "precision": float(precision_score(y_train, y_train_pred, zero_division=0)),
            "recall": float(recall_score(y_train, y_train_pred, zero_division=0)),
            "f1": float(f1_score(y_train, y_train_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_train, y_train_proba))
        }
        
        # Save model and label encoders
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        model_path = models_dir / "best_xgboost_model.pkl"
        encoders_path = models_dir / "label_encoders.pkl"
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        with open(encoders_path, 'wb') as f:
            pickle.dump(label_encoders, f)
        
        print(f"Model saved to {model_path}")
        
        # Get feature IDs for train set
        # Create a mapping from DataFrame index to feature ID
        # The DataFrame index corresponds to the position in the features list
        feature_id_map = {idx: features[idx].id for idx in range(len(features))}
        train_indices = X_train.index.tolist()
        feature_ids = [feature_id_map[idx] for idx in train_indices]
        
        # Save predictions to database with source="train"
        predictions_to_save = []
        for i, (feature_id, pred, prob) in enumerate(zip(feature_ids, y_train_pred, y_train_proba)):
            prediction = Prediction(
                feature_id=feature_id,
                prediction=int(pred),
                probability=float(prob),
                source="train",
                model_name="XGBoost"
            )
            predictions_to_save.append(prediction)
        
        db.bulk_save_objects(predictions_to_save)
        db.commit()
        
        print(f"Saved {len(predictions_to_save)} predictions to database")
        
        return TrainModelResponse(
            message="Model trained successfully",
            model_path=str(model_path),
            train_samples=len(X_train),
            test_samples=len(X_new_input),
            metrics=metrics,
            predictions_saved=len(predictions_to_save)
        )
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error training model: {str(e)}")

