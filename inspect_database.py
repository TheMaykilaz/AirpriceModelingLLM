"""
Script to inspect database structure
"""
from sqlalchemy import inspect, create_engine
from app.database import engine, Base
from app.models import Feature, Prediction, InferenceInput
import os

def get_database_structure():
    """Get and display database structure"""
    inspector = inspect(engine)
    
    print("=" * 80)
    print("DATABASE STRUCTURE")
    print("=" * 80)
    print(f"\nDatabase: {engine.url}")
    print(f"\nTables: {inspector.get_table_names()}")
    
    for table_name in inspector.get_table_names():
        print("\n" + "-" * 80)
        print(f"Table: {table_name}")
        print("-" * 80)
        
        columns = inspector.get_columns(table_name)
        print(f"\nColumns ({len(columns)}):")
        print(f"{'Column Name':<30} {'Type':<25} {'Nullable':<10} {'Primary Key':<12}")
        print("-" * 80)
        
        for col in columns:
            col_type = str(col['type'])
            nullable = "Yes" if col['nullable'] else "No"
            primary_key = "Yes" if col.get('primary_key', False) else "No"
            print(f"{col['name']:<30} {col_type:<25} {nullable:<10} {primary_key:<12}")
        
        # Get foreign keys
        foreign_keys = inspector.get_foreign_keys(table_name)
        if foreign_keys:
            print(f"\nForeign Keys:")
            for fk in foreign_keys:
                print(f"  {fk['constrained_columns']} -> {fk['referred_table']}.{fk['referred_columns']}")
        
        # Get indexes
        indexes = inspector.get_indexes(table_name)
        if indexes:
            print(f"\nIndexes:")
            for idx in indexes:
                unique = "UNIQUE" if idx['unique'] else "INDEX"
                print(f"  {unique}: {idx['name']} on {idx['column_names']}")
    
    # Show record counts
    print("\n" + "=" * 80)
    print("RECORD COUNTS")
    print("=" * 80)
    
    from sqlalchemy.orm import Session
    from app.database import SessionLocal
    
    db = SessionLocal()
    try:
        feature_count = db.query(Feature).count()
        prediction_count = db.query(Prediction).count()
        inference_count = db.query(InferenceInput).count()
        
        print(f"\nFeatures table: {feature_count} records")
        print(f"Predictions table: {prediction_count} records")
        print(f"Inference Inputs table: {inference_count} records")
    finally:
        db.close()
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    get_database_structure()

