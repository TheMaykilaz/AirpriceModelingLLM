# Quick Start Guide

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Initialize Database

```bash
python init_database.py
```

This loads data from `customer_booking.csv` into the database.

## 3. Start the Server

```bash
uvicorn app.main:app --reload
```

The server will be available at `http://localhost:8000`

## 4. Train the Model

Open a new terminal and run:

```bash
curl -X POST "http://localhost:8000/train-model"
```

Or visit `http://localhost:8000/docs` and use the interactive API documentation.

## 5. Make a Prediction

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

## View API Documentation

Visit `http://localhost:8000/docs` for interactive Swagger UI documentation.

