"""
Monitoring endpoint for FastAPI - generates Evidently AI dashboard on request
"""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from sqlalchemy.orm import Session
from app.database import get_db
from app.models import Feature, InferenceInput, Prediction
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import os

# Evidently imports
try:
    from evidently import ColumnMapping
    from evidently.report import Report
    from evidently.metrics import (
        DataDriftTable,
        DatasetDriftMetric,
        DataQualityMetrics,
        TargetDriftMetric,
        ClassificationQualityMetric,
        ClassificationClassBalance,
        ClassificationConfusionMatrix,
    )
except ImportError:
    from evidently.pipeline.column_mapping import ColumnMapping
    from evidently.report import Report
    from evidently.metrics import (
        DataDriftTable,
        DatasetDriftMetric,
        DataQualityMetrics,
        TargetDriftMetric,
        ClassificationQualityMetric,
        ClassificationClassBalance,
        ClassificationConfusionMatrix,
    )

router = APIRouter(tags=["monitoring"])


def extract_reference_data(db: Session, limit: int = 10000):
    """Extract reference data from features table"""
    features = db.query(Feature).limit(limit).all()
    
    if len(features) == 0:
        raise ValueError("No reference data found in features table")
    
    data = []
    for f in features:
        record = f.to_dict()
        record['timestamp'] = f.timestamp
        record['id'] = f.id
        data.append(record)
    
    return pd.DataFrame(data)


def extract_current_data(db: Session, limit: int = 1000):
    """Extract current data from inference_inputs table"""
    inference_inputs = db.query(InferenceInput).order_by(InferenceInput.timestamp.desc()).limit(limit).all()
    
    if len(inference_inputs) == 0:
        return None
    
    data = []
    for inp in inference_inputs:
        record = inp.input_data.copy() if isinstance(inp.input_data, dict) else json.loads(inp.input_data)
        record['timestamp'] = inp.timestamp
        record['id'] = inp.id
        data.append(record)
    
    return pd.DataFrame(data)


def prepare_datasets(reference_df: pd.DataFrame, current_df: pd.DataFrame = None):
    """Prepare both datasets with matching structure"""
    feature_columns = [
        'num_passengers', 'sales_channel', 'trip_type', 'purchase_lead',
        'length_of_stay', 'flight_hour', 'flight_day', 'route',
        'booking_origin', 'wants_extra_baggage', 'wants_preferred_seat',
        'wants_in_flight_meals', 'flight_duration'
    ]
    
    reference_prepared = reference_df[feature_columns + ['booking_complete', 'timestamp']].copy()
    
    if current_df is None or len(current_df) == 0:
        # Use sample from reference for demonstration
        current_prepared = reference_df.sample(min(1000, len(reference_df)))[feature_columns + ['timestamp']].copy()
        current_prepared['booking_complete'] = None
    else:
        missing_cols = [col for col in feature_columns if col not in current_df.columns]
        if missing_cols:
            for col in missing_cols:
                current_df[col] = None
        
        current_prepared = current_df[feature_columns + ['timestamp']].copy()
        
        if 'booking_complete' not in current_df.columns:
            current_prepared['booking_complete'] = None
        else:
            current_prepared['booking_complete'] = current_df['booking_complete']
    
    # Ensure data types match
    for col in feature_columns:
        if col in reference_prepared.columns and col in current_prepared.columns:
            ref_dtype = reference_prepared[col].dtype
            try:
                current_prepared[col] = current_prepared[col].astype(ref_dtype)
            except:
                pass  # Skip if conversion fails
    
    return reference_prepared, current_prepared, feature_columns


def generate_dashboard_html(reference_df: pd.DataFrame, current_df: pd.DataFrame, 
                            feature_columns: list, predictions_df: pd.DataFrame = None):
    """Generate Evidently dashboard HTML"""
    # Prepare column mapping
    numerical_features = [col for col in feature_columns if reference_df[col].dtype in ['int64', 'float64']]
    categorical_features = [col for col in feature_columns if reference_df[col].dtype == 'object']
    
    has_target = 'booking_complete' in current_df.columns and not current_df['booking_complete'].isna().all()
    has_predictions = predictions_df is not None and len(predictions_df) > 0
    
    column_mapping = ColumnMapping(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        target='booking_complete' if has_target else None,
        prediction='prediction' if has_predictions else None
    )
    
    # Build metrics list
    metrics = [
        DataDriftTable(),
        DatasetDriftMetric(),
        DataQualityMetrics()
    ]
    
    if has_target:
        metrics.append(TargetDriftMetric())
    
    if has_predictions and has_target:
        current_with_pred = current_df.merge(
            predictions_df[['id', 'prediction', 'probability']],
            left_on='id',
            right_on='id',
            how='inner'
        )
        if not current_with_pred['booking_complete'].isna().all():
            metrics.extend([
                ClassificationQualityMetric(),
                ClassificationClassBalance(),
                ClassificationConfusionMatrix()
            ])
    
    # Create report
    report = Report(metrics=metrics)
    
    # Prepare data
    ref_data = reference_df[feature_columns].copy()
    if has_target and 'booking_complete' in reference_df.columns:
        ref_data['booking_complete'] = reference_df['booking_complete']
    
    curr_data = current_df[feature_columns].copy()
    if has_target and 'booking_complete' in current_df.columns:
        curr_data['booking_complete'] = current_df['booking_complete']
    
    if has_predictions:
        curr_data = curr_data.merge(
            predictions_df[['id', 'prediction', 'probability']],
            left_on='id',
            right_on='id',
            how='left'
        )
    
    # Run report
    report.run(
        reference_data=ref_data,
        current_data=curr_data,
        column_mapping=column_mapping
    )
    
    # Generate HTML
    html_content = report.get_html()
    
    return html_content


@router.get("/monitor", response_class=HTMLResponse)
def get_monitoring_dashboard(
    reference_limit: int = 10000,
    current_limit: int = 1000,
    db: Session = Depends(get_db)
):
    """
    Generate and return Evidently AI monitoring dashboard as HTML
    
    Parameters:
    - reference_limit: Number of reference records to use (default: 10000)
    - current_limit: Number of current records to use (default: 1000)
    
    Returns:
    - HTML dashboard with monitoring metrics
    """
    try:
        # Extract data
        reference_df = extract_reference_data(db, limit=reference_limit)
        current_df = extract_current_data(db, limit=current_limit)
        
        # Prepare datasets
        reference_prepared, current_prepared, feature_columns = prepare_datasets(reference_df, current_df)
        
        # Get predictions if available
        predictions = db.query(Prediction).filter(Prediction.source == "inference").limit(current_limit).all()
        predictions_df = None
        if predictions:
            pred_data = []
            for pred in predictions:
                pred_data.append({
                    'id': pred.feature_id if pred.feature_id else pred.id,
                    'prediction': pred.prediction,
                    'probability': pred.probability
                })
            predictions_df = pd.DataFrame(pred_data)
        
        # Generate dashboard
        html_content = generate_dashboard_html(
            reference_prepared, current_prepared, feature_columns, predictions_df
        )
        
        return HTMLResponse(content=html_content)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating dashboard: {str(e)}")


@router.get("/monitor/save")
def save_monitoring_dashboard(
    reference_limit: int = 10000,
    current_limit: int = 1000,
    filename: str = None,
    db: Session = Depends(get_db)
):
    """
    Generate and save Evidently AI monitoring dashboard as HTML file
    
    Parameters:
    - reference_limit: Number of reference records to use (default: 10000)
    - current_limit: Number of current records to use (default: 1000)
    - filename: Optional custom filename (default: auto-generated with timestamp)
    
    Returns:
    - File path where dashboard was saved
    """
    try:
        # Extract data
        reference_df = extract_reference_data(db, limit=reference_limit)
        current_df = extract_current_data(db, limit=current_limit)
        
        # Prepare datasets
        reference_prepared, current_prepared, feature_columns = prepare_datasets(reference_df, current_df)
        
        # Get predictions if available
        predictions = db.query(Prediction).filter(Prediction.source == "inference").limit(current_limit).all()
        predictions_df = None
        if predictions:
            pred_data = []
            for pred in predictions:
                pred_data.append({
                    'id': pred.feature_id if pred.feature_id else pred.id,
                    'prediction': pred.prediction,
                    'probability': pred.probability
                })
            predictions_df = pd.DataFrame(pred_data)
        
        # Generate dashboard
        html_content = generate_dashboard_html(
            reference_prepared, current_prepared, feature_columns, predictions_df
        )
        
        # Save to file
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"monitoring_dashboard_{timestamp}.html"
        
        filepath = reports_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return {
            "message": "Dashboard saved successfully",
            "filepath": str(filepath),
            "reference_records": len(reference_prepared),
            "current_records": len(current_prepared),
            "has_predictions": predictions_df is not None and len(predictions_df) > 0
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating dashboard: {str(e)}")

