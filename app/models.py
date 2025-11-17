"""
SQLAlchemy database models
"""
from sqlalchemy import Column, Integer, Float, String, DateTime, Boolean, JSON, Text
from sqlalchemy.sql import func
from app.database import Base


class Feature(Base):
    """Features table - stores all feature data with timestamps"""
    __tablename__ = "features"
    
    id = Column(Integer, primary_key=True, index=True)
    num_passengers = Column(Integer)
    sales_channel = Column(String)
    trip_type = Column(String)
    purchase_lead = Column(Integer)
    length_of_stay = Column(Integer)
    flight_hour = Column(Integer)
    flight_day = Column(String)
    route = Column(String)
    booking_origin = Column(String)
    wants_extra_baggage = Column(Integer)
    wants_preferred_seat = Column(Integer)
    wants_in_flight_meals = Column(Integer)
    flight_duration = Column(Float)
    booking_complete = Column(Integer)  # Target variable
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    
    def to_dict(self):
        """Convert to dictionary for model training"""
        return {
            'num_passengers': self.num_passengers,
            'sales_channel': self.sales_channel,
            'trip_type': self.trip_type,
            'purchase_lead': self.purchase_lead,
            'length_of_stay': self.length_of_stay,
            'flight_hour': self.flight_hour,
            'flight_day': self.flight_day,
            'route': self.route,
            'booking_origin': self.booking_origin,
            'wants_extra_baggage': self.wants_extra_baggage,
            'wants_preferred_seat': self.wants_preferred_seat,
            'wants_in_flight_meals': self.wants_in_flight_meals,
            'flight_duration': self.flight_duration,
            'booking_complete': self.booking_complete
        }


class Prediction(Base):
    """Predictions table - stores prediction results"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    feature_id = Column(Integer)  # Reference to features table
    prediction = Column(Integer)  # 0 or 1
    probability = Column(Float)  # Probability of class 1
    source = Column(String)  # "train" or "inference"
    model_name = Column(String, default="XGBoost")
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class InferenceInput(Base):
    """Inference inputs table - stores all input parameters from HTTP requests"""
    __tablename__ = "inference_inputs"
    
    id = Column(Integer, primary_key=True, index=True)
    input_data = Column(JSON)  # Store all input parameters as JSON
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

