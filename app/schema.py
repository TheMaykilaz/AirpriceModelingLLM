"""
Database schema endpoint
"""
from fastapi import APIRouter, Depends
from sqlalchemy import inspect
from sqlalchemy.orm import Session
from app.database import engine, get_db
from app.models import Feature, Prediction, InferenceInput
from typing import Dict, List, Any

router = APIRouter(tags=["database"])


@router.get("/schema")
def get_schema(db: Session = Depends(get_db)):
    """
    Get database schema information including tables, columns, and record counts
    """
    inspector = inspect(engine)
    
    schema_info = {
        "database_url": str(engine.url).replace(str(engine.url.password), "***") if engine.url.password else str(engine.url),
        "tables": []
    }
    
    for table_name in inspector.get_table_names():
        columns = inspector.get_columns(table_name)
        foreign_keys = inspector.get_foreign_keys(table_name)
        indexes = inspector.get_indexes(table_name)
        
        # Get record count
        record_count = 0
        if table_name == "features":
            record_count = db.query(Feature).count()
        elif table_name == "predictions":
            record_count = db.query(Prediction).count()
        elif table_name == "inference_inputs":
            record_count = db.query(InferenceInput).count()
        
        table_info = {
            "table_name": table_name,
            "record_count": record_count,
            "columns": [
                {
                    "name": col['name'],
                    "type": str(col['type']),
                    "nullable": col['nullable'],
                    "primary_key": col.get('primary_key', False),
                    "default": str(col.get('default', '')) if col.get('default') else None
                }
                for col in columns
            ],
            "foreign_keys": [
                {
                    "columns": fk['constrained_columns'],
                    "references": f"{fk['referred_table']}.{fk['referred_columns']}"
                }
                for fk in foreign_keys
            ],
            "indexes": [
                {
                    "name": idx['name'],
                    "columns": idx['column_names'],
                    "unique": idx['unique']
                }
                for idx in indexes
            ]
        }
        
        schema_info["tables"].append(table_info)
    
    return schema_info


@router.get("/schema/{table_name}")
def get_table_schema(table_name: str, db: Session = Depends(get_db)):
    """
    Get detailed schema information for a specific table
    """
    inspector = inspect(engine)
    
    if table_name not in inspector.get_table_names():
        return {"error": f"Table '{table_name}' not found"}
    
    columns = inspector.get_columns(table_name)
    foreign_keys = inspector.get_foreign_keys(table_name)
    indexes = inspector.get_indexes(table_name)
    
    # Get record count
    record_count = 0
    if table_name == "features":
        record_count = db.query(Feature).count()
    elif table_name == "predictions":
        record_count = db.query(Prediction).count()
    elif table_name == "inference_inputs":
        record_count = db.query(InferenceInput).count()
    
    # Get sample data (first 5 records)
    sample_data = []
    try:
        if table_name == "features":
            samples = db.query(Feature).limit(5).all()
            sample_data = [f.to_dict() for f in samples]
        elif table_name == "predictions":
            samples = db.query(Prediction).limit(5).all()
            sample_data = [
                {
                    "id": p.id,
                    "feature_id": p.feature_id,
                    "prediction": p.prediction,
                    "probability": p.probability,
                    "source": p.source,
                    "model_name": p.model_name,
                    "timestamp": p.timestamp.isoformat() if p.timestamp else None
                }
                for p in samples
            ]
        elif table_name == "inference_inputs":
            samples = db.query(InferenceInput).limit(5).all()
            sample_data = [
                {
                    "id": i.id,
                    "input_data": i.input_data,
                    "timestamp": i.timestamp.isoformat() if i.timestamp else None
                }
                for i in samples
            ]
    except Exception as e:
        sample_data = {"error": str(e)}
    
    return {
        "table_name": table_name,
        "record_count": record_count,
        "columns": [
            {
                "name": col['name'],
                "type": str(col['type']),
                "nullable": col['nullable'],
                "primary_key": col.get('primary_key', False),
                "default": str(col.get('default', '')) if col.get('default') else None
            }
            for col in columns
        ],
        "foreign_keys": [
            {
                "columns": fk['constrained_columns'],
                "references": f"{fk['referred_table']}.{fk['referred_columns']}"
            }
            for fk in foreign_keys
        ],
        "indexes": [
            {
                "name": idx['name'],
                "columns": idx['column_names'],
                "unique": idx['unique']
            }
            for idx in indexes
        ],
        "sample_data": sample_data
    }

