"""
Pydantic schemas for request/response validation
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class PredictionRequest(BaseModel):
    """Schema for prediction request"""
    num_passengers: int = Field(..., ge=1, description="Number of passengers")
    sales_channel: str = Field(..., description="Sales channel")
    trip_type: str = Field(..., description="Type of trip")
    purchase_lead: int = Field(..., ge=0, description="Days before flight")
    length_of_stay: int = Field(..., ge=0, description="Length of stay in days")
    flight_hour: int = Field(..., ge=0, le=23, description="Hour of flight (0-23)")
    flight_day: str = Field(..., description="Day of flight")
    route: str = Field(..., description="Flight route")
    booking_origin: str = Field(..., description="Origin of booking")
    wants_extra_baggage: int = Field(..., ge=0, le=1, description="Wants extra baggage (0 or 1)")
    wants_preferred_seat: int = Field(..., ge=0, le=1, description="Wants preferred seat (0 or 1)")
    wants_in_flight_meals: int = Field(..., ge=0, le=1, description="Wants in-flight meals (0 or 1)")
    flight_duration: float = Field(..., ge=0, description="Flight duration in hours")
    
    class Config:
        schema_extra = {
            "example": {
                "num_passengers": 2,
                "sales_channel": "Internet",
                "trip_type": "RoundTrip",
                "purchase_lead": 45,
                "length_of_stay": 5,
                "flight_hour": 14,
                "flight_day": "Mon",
                "route": "AKLDEL",
                "booking_origin": "India",
                "wants_extra_baggage": 1,
                "wants_preferred_seat": 0,
                "wants_in_flight_meals": 1,
                "flight_duration": 12.5
            }
        }


class PredictionResponse(BaseModel):
    """Schema for prediction response"""
    prediction: int = Field(..., description="Predicted class (0 or 1)")
    probability: float = Field(..., ge=0, le=1, description="Probability of class 1")
    model_name: str = Field(..., description="Name of the model used")
    inference_id: int = Field(..., description="ID of the inference input record")
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": 1,
                "probability": 0.85,
                "model_name": "XGBoost",
                "inference_id": 123
            }
        }


class TrainModelResponse(BaseModel):
    """Schema for training response"""
    message: str
    model_path: str
    train_samples: int
    test_samples: int
    metrics: dict
    predictions_saved: int
    
    class Config:
        schema_extra = {
            "example": {
                "message": "Model trained successfully",
                "model_path": "models/best_xgboost_model.pkl",
                "train_samples": 45000,
                "test_samples": 5000,
                "metrics": {
                    "accuracy": 0.85,
                    "precision": 0.82,
                    "recall": 0.88,
                    "f1": 0.85,
                    "roc_auc": 0.92
                },
                "predictions_saved": 45000
            }
        }

