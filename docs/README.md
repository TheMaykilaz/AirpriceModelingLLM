# Booking Prediction FastAPI Application

## Overview

This FastAPI application provides endpoints for training and predicting airline booking completion. The application uses a machine learning model (XGBoost) to predict whether a booking will be completed based on various features.

## Features

- Database Integration: SQLite database with three tables:
  - `features`: Stores all feature data with timestamps
  - `predictions`: Stores prediction results with source ("train" or "inference")
  - `inference_inputs`: Stores all input parameters from HTTP requests

- Training Endpoint: Train the model using data from the database
- Prediction Endpoint: Make predictions on new booking data
- Automatic Data Management: All predictions and inputs are automatically stored in the database

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Initialize the database with data from the CSV file:
```bash
python init_database.py
```

This will load data from `customer_booking.csv` into the `features` table. If the database already contains data, you'll be prompted to clear and reload.

## Starting the FastAPI Server

Start the server using uvicorn:

```bash
uvicorn app.main:app --reload
```

The server will start on `http://localhost:8000` by default.

- **API Documentation**: Visit `http://localhost:8000/docs` for interactive Swagger UI
- **Alternative Docs**: Visit `http://localhost:8000/redoc` for ReDoc documentation

## API Endpoints

### 1. Train Model

Endpoint: `POST /train-model`

Description: 
- Reads all records from the `features` table
- Splits data into 90% training and 10% new_input
- Trains an XGBoost model
- Saves the model to `models/` directory
- Adds predictions on training data to the `predictions` table with `source="train"`

Request: No body required

Response Example:
```json
{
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
```

**Example using curl**:
```bash
curl -X POST "http://localhost:8000/train-model"
```

**Example using Python requests**:
```python
import requests

response = requests.post("http://localhost:8000/train-model")
print(response.json())
```

### 2. Predict

Endpoint: `POST /predict`

Description:
- Accepts booking features as JSON
- Stores input in `inference_inputs` table
- Returns prediction and probability
- Stores prediction in `predictions` table with `source="inference"`

Request Body:
```json
{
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
```

Response Example:
```json
{
  "prediction": 1,
  "probability": 0.85,
  "model_name": "XGBoost",
  "inference_id": 123
}
```

Example using curl:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Example using Python requests:
```python
import requests

data = {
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

response = requests.post("http://localhost:8000/predict", json=data)
print(response.json())
```

### 3. Health Check

Endpoint: `GET /health`

Description: Check if the API is running

Response:
```json
{
  "status": "healthy"
}
```

## Database Structure

### Features Table

Stores all feature data with timestamps. Each record represents a booking with the following columns:

- `id` (Integer, Primary Key): Unique identifier
- `num_passengers` (Integer): Number of passengers
- `sales_channel` (String): Sales channel (e.g., "Internet", "Mobile")
- `trip_type` (String): Type of trip (e.g., "RoundTrip", "OneWay")
- `purchase_lead` (Integer): Days before flight
- `length_of_stay` (Integer): Length of stay in days
- `flight_hour` (Integer): Hour of flight (0-23)
- `flight_day` (String): Day of flight (e.g., "Mon", "Tue")
- `route` (String): Flight route code
- `booking_origin` (String): Origin country of booking
- `wants_extra_baggage` (Integer): 0 or 1
- `wants_preferred_seat` (Integer): 0 or 1
- `wants_in_flight_meals` (Integer): 0 or 1
- `flight_duration` (Float): Flight duration in hours
- `booking_complete` (Integer): Target variable (0 or 1)
- `timestamp` (DateTime): Timestamp when record was created

### Predictions Table

Stores prediction results with source information:

- `id` (Integer, Primary Key): Unique identifier
- `feature_id` (Integer): Reference to features table (NULL for inference predictions)
- `prediction` (Integer): Predicted class (0 or 1)
- `probability` (Float): Probability of class 1 (0.0 to 1.0)
- `source` (String): "train" or "inference"
- `model_name` (String): Name of the model used (default: "XGBoost")
- `timestamp` (DateTime): Timestamp when prediction was made

### Inference Inputs Table

Stores all input parameters from HTTP requests for predictions:

- `id` (Integer, Primary Key): Unique identifier
- `input_data` (JSON): All input parameters stored as JSON
- `timestamp` (DateTime): Timestamp when request was received

## Examples of Saved Predictions

### Training Predictions

After calling `/train-model`, predictions are saved with `source="train"`:

```sql
SELECT * FROM predictions WHERE source = 'train' LIMIT 5;
```

Example records:
```
id | feature_id | prediction | probability | source | model_name | timestamp
1  | 1          | 1          | 0.85        | train  | XGBoost    | 2024-01-15 10:30:00
2  | 2          | 0          | 0.23        | train  | XGBoost    | 2024-01-15 10:30:00
3  | 3          | 1          | 0.92        | train  | XGBoost    | 2024-01-15 10:30:00
```

### Inference Predictions

After calling `/predict`, predictions are saved with `source="inference"`:

```sql
SELECT * FROM predictions WHERE source = 'inference' LIMIT 5;
```

Example records:
```
id | feature_id | prediction | probability | source     | model_name | timestamp
101| NULL       | 1          | 0.78        | inference  | XGBoost    | 2024-01-15 11:00:00
102| NULL       | 0          | 0.31        | inference  | XGBoost    | 2024-01-15 11:01:00
103| NULL       | 1          | 0.89        | inference  | XGBoost    | 2024-01-15 11:02:00
```

### Inference Inputs

All prediction requests are stored in `inference_inputs`:

```sql
SELECT * FROM inference_inputs LIMIT 5;
```

Example records:
```
id | input_data                                                                                    | timestamp
1  | {"num_passengers": 2, "sales_channel": "Internet", "trip_type": "RoundTrip", ...}           | 2024-01-15 11:00:00
2  | {"num_passengers": 1, "sales_channel": "Mobile", "trip_type": "OneWay", ...}                | 2024-01-15 11:01:00
```

## Project Structure

```
airportML/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── database.py          # Database configuration
│   ├── models.py            # SQLAlchemy models
│   ├── schemas.py           # Pydantic schemas
│   ├── training.py          # Training endpoint
│   └── predict.py           # Prediction endpoint
├── models/                  # Saved models directory
│   ├── best_xgboost_model.pkl
│   └── label_encoders.pkl
├── customer_booking.csv     # Source data
├── init_database.py         # Database initialization script
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── booking_prediction.db    # SQLite database (created automatically)
```

## Workflow

1. Initialize Database: Run `python init_database.py` to load data from CSV
2. Start Server: Run `uvicorn app.main:app --reload`
3. Train Model: Call `POST /train-model` to train the model
4. Make Predictions: Call `POST /predict` with booking features
5. View Results: Check the database tables for stored predictions and inputs

## Notes

- The model uses XGBoost classifier with automatic class imbalance handling
- Categorical features are automatically encoded using LabelEncoder
- All predictions and inputs are automatically logged to the database
- The database uses SQLite by default, but can be configured to use PostgreSQL or MySQL by setting the `DATABASE_URL` environment variable

## Troubleshooting

- Model not found error: Make sure to train the model first using `/train-model`
- Database errors: Ensure the database is initialized using `init_database.py`
- Encoding errors: The CSV loader tries multiple encodings automatically

## License

AirPriceTech Data Science Team
