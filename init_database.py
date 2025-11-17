"""
Initialize database with data from customer_booking.csv
"""
import pandas as pd
from sqlalchemy.orm import Session
from app.database import engine, SessionLocal, Base
from app.models import Feature
from datetime import datetime
import sys

def load_csv_with_encoding(filename):
    """Load CSV trying different encodings"""
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    for encoding in encodings:
        try:
            df = pd.read_csv(filename, encoding=encoding)
            print(f"Successfully loaded with encoding: {encoding}")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read CSV file with any standard encoding")


def init_database(csv_file='customer_booking.csv'):
    """Initialize database with data from CSV"""
    # Create tables
    Base.metadata.create_all(bind=engine)
    
    db = SessionLocal()
    
    try:
        # Check if data already exists
        existing_count = db.query(Feature).count()
        if existing_count > 0:
            print(f"Database already contains {existing_count} records.")
            print("Clearing existing data and reloading...")
            db.query(Feature).delete()
            db.commit()
            print("Cleared existing data.")
        
        # Load CSV
        print(f"Loading data from {csv_file}...")
        df = load_csv_with_encoding(csv_file)
        print(f"Loaded {len(df)} records")
        
        # Insert into database
        print("Inserting records into database...")
        features = []
        for idx, row in df.iterrows():
            feature = Feature(
                num_passengers=int(row['num_passengers']),
                sales_channel=str(row['sales_channel']),
                trip_type=str(row['trip_type']),
                purchase_lead=int(row['purchase_lead']),
                length_of_stay=int(row['length_of_stay']),
                flight_hour=int(row['flight_hour']),
                flight_day=str(row['flight_day']),
                route=str(row['route']),
                booking_origin=str(row['booking_origin']),
                wants_extra_baggage=int(row['wants_extra_baggage']),
                wants_preferred_seat=int(row['wants_preferred_seat']),
                wants_in_flight_meals=int(row['wants_in_flight_meals']),
                flight_duration=float(row['flight_duration']),
                booking_complete=int(row['booking_complete']),
                timestamp=datetime.now()
            )
            features.append(feature)
            
            # Batch insert every 1000 records
            if len(features) >= 1000:
                db.bulk_save_objects(features)
                db.commit()
                print(f"Inserted {idx + 1} records...")
                features = []
        
        # Insert remaining records
        if features:
            db.bulk_save_objects(features)
            db.commit()
        
        total_count = db.query(Feature).count()
        print(f"\nDatabase initialized successfully!")
        print(f"Total records in database: {total_count}")
        
    except Exception as e:
        db.rollback()
        print(f"Error initializing database: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else 'customer_booking.csv'
    init_database(csv_file)

