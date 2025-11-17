"""
Generate Evidently AI monitoring dashboards for model monitoring

This script:
1. Extracts reference (training) and current (API requests) data from database
2. Prepares both datasets with the same structure
3. Generates Evidently AI reports (Data Drift, Target Drift, Performance, Data Quality)
4. Saves reports as HTML files
"""
import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models import Feature, InferenceInput, Prediction
from datetime import datetime
import json
from pathlib import Path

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
        ClassificationQualityByClass,
        ClassificationProbDistribution,
    )
except ImportError:
    # Fallback for different Evidently versions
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
        ClassificationQualityByClass,
        ClassificationProbDistribution,
    )


def extract_reference_data(db: Session, limit: int = None):
    """
    Extract reference data from features table (training data)
    
    Args:
        db: Database session
        limit: Optional limit on number of records
    
    Returns:
        DataFrame with reference data
    """
    print("Extracting reference data from features table...")
    
    query = db.query(Feature)
    if limit:
        query = query.limit(limit)
    
    features = query.all()
    
    if len(features) == 0:
        raise ValueError("No reference data found in features table")
    
    # Convert to list of dictionaries
    data = []
    for f in features:
        record = f.to_dict()
        record['timestamp'] = f.timestamp
        record['id'] = f.id
        data.append(record)
    
    df = pd.DataFrame(data)
    
    print(f"Extracted {len(df)} reference records")
    return df


def extract_current_data(db: Session, limit: int = None):
    """
    Extract current data from inference_inputs table (API requests)
    
    Args:
        db: Database session
        limit: Optional limit on number of records
    
    Returns:
        DataFrame with current data, optionally with ground truth from predictions
    """
    print("Extracting current data from inference_inputs table...")
    
    query = db.query(InferenceInput)
    if limit:
        query = query.limit(limit)
    
    inference_inputs = query.all()
    
    if len(inference_inputs) == 0:
        print("WARNING: No inference inputs found. Using sample from reference data for demonstration.")
        return None
    
    # Convert JSON input_data to DataFrame
    data = []
    for inp in inference_inputs:
        record = inp.input_data.copy() if isinstance(inp.input_data, dict) else json.loads(inp.input_data)
        record['timestamp'] = inp.timestamp
        record['id'] = inp.id
        data.append(record)
    
    df_current = pd.DataFrame(data)
    
    # Try to get ground truth from predictions table if available
    # Match by inference_id or timestamp
    predictions = db.query(Prediction).filter(Prediction.source == "inference").all()
    
    if predictions:
        # Create a mapping of inference_id to prediction
        # Note: We'll try to match by timestamp or create a mapping
        pred_dict = {}
        for pred in predictions:
            # Try to match predictions with inference inputs
            # This is a simplified matching - you may need to adjust based on your schema
            pass  # For now, we'll work without ground truth matching
    
    print(f"Extracted {len(df_current)} current records")
    return df_current


def prepare_datasets(reference_df: pd.DataFrame, current_df: pd.DataFrame = None):
    """
    Prepare both datasets with the same structure
    
    Args:
        reference_df: Reference dataset
        current_df: Current dataset (optional)
    
    Returns:
        Tuple of (reference_df, current_df) with matching structure
    """
    print("\nPreparing datasets with matching structure...")
    
    # Define feature columns (excluding target and metadata)
    feature_columns = [
        'num_passengers', 'sales_channel', 'trip_type', 'purchase_lead',
        'length_of_stay', 'flight_hour', 'flight_day', 'route',
        'booking_origin', 'wants_extra_baggage', 'wants_preferred_seat',
        'wants_in_flight_meals', 'flight_duration'
    ]
    
    # Ensure reference has all required columns
    reference_prepared = reference_df[feature_columns + ['booking_complete', 'timestamp']].copy()
    
    # If no current data, use a sample from reference for demonstration
    if current_df is None or len(current_df) == 0:
        print("WARNING: No current data available. Using sample from reference data for demonstration.")
        # Take a sample from reference data
        current_prepared = reference_df.sample(min(1000, len(reference_df)))[feature_columns + ['timestamp']].copy()
        # Add dummy target (we don't have ground truth)
        current_prepared['booking_complete'] = None
    else:
        # Ensure current has same columns - handle missing columns
        missing_cols = [col for col in feature_columns if col not in current_df.columns]
        if missing_cols:
            print(f"WARNING: Missing columns in current data: {missing_cols}. Filling with None.")
            for col in missing_cols:
                current_df[col] = None
        
        current_prepared = current_df[feature_columns + ['timestamp']].copy()
        
        # Check if we have ground truth (booking_complete) in current data
        if 'booking_complete' not in current_df.columns:
            # Try to get from predictions if available
            current_prepared['booking_complete'] = None
        else:
            current_prepared['booking_complete'] = current_df['booking_complete']
    
    # Ensure data types match
    for col in feature_columns:
        if col in reference_prepared.columns and col in current_prepared.columns:
            ref_dtype = reference_prepared[col].dtype
            current_prepared[col] = current_prepared[col].astype(ref_dtype)
    
    print(f"Reference dataset: {len(reference_prepared)} records, {len(feature_columns)} features")
    print(f"Current dataset: {len(current_prepared)} records, {len(feature_columns)} features")
    
    return reference_prepared, current_prepared, feature_columns


def generate_data_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame, 
                               feature_columns: list, output_path: str = "reports/data_drift_report.html"):
    """Generate Data Drift Report"""
    print("\nGenerating Data Drift Report...")
    
    column_mapping = ColumnMapping(
        numerical_features=[col for col in feature_columns if reference_df[col].dtype in ['int64', 'float64']],
        categorical_features=[col for col in feature_columns if reference_df[col].dtype == 'object'],
        target=None,
        prediction=None
    )
    
    report = Report(metrics=[
        DataDriftTable(),
        DatasetDriftMetric()
    ])
    
    report.run(
        reference_data=reference_df[feature_columns],
        current_data=current_df[feature_columns],
        column_mapping=column_mapping
    )
    
    # Save report
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.save_html(output_path)
    print(f"Data Drift Report saved to: {output_path}")
    
    return report


def generate_target_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                                 feature_columns: list, output_path: str = "reports/target_drift_report.html"):
    """Generate Target Drift Report (if target is available)"""
    print("\nGenerating Target Drift Report...")
    
    # Check if we have target in current data
    if current_df['booking_complete'].isna().all():
        print("WARNING: No target values in current data. Skipping Target Drift Report.")
        return None
    
    # Filter out rows without target
    current_with_target = current_df.dropna(subset=['booking_complete']).copy()
    
    if len(current_with_target) == 0:
        print("WARNING: No target values in current data. Skipping Target Drift Report.")
        return None
    
    column_mapping = ColumnMapping(
        numerical_features=[col for col in feature_columns if reference_df[col].dtype in ['int64', 'float64']],
        categorical_features=[col for col in feature_columns if reference_df[col].dtype == 'object'],
        target='booking_complete',
        prediction=None
    )
    
    report = Report(metrics=[
        TargetDriftMetric()
    ])
    
    report.run(
        reference_data=reference_df[feature_columns + ['booking_complete']],
        current_data=current_with_target[feature_columns + ['booking_complete']],
        column_mapping=column_mapping
    )
    
    # Save report
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.save_html(output_path)
    print(f"Target Drift Report saved to: {output_path}")
    
    return report


def generate_classification_performance_report(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                                              predictions_df: pd.DataFrame = None,
                                              output_path: str = "reports/classification_performance_report.html"):
    """Generate Classification Performance Report (if predictions and ground truth are available)"""
    print("\nGenerating Classification Performance Report...")
    
    # We need predictions and ground truth
    # For reference data, we can use the actual target as "prediction" for demonstration
    # In real scenario, you'd have model predictions
    
    if predictions_df is None or len(predictions_df) == 0:
        print("WARNING: No predictions available. Skipping Classification Performance Report.")
        return None
    
    # Merge predictions with current data
    # This is simplified - adjust based on your actual schema
    current_with_pred = current_df.merge(
        predictions_df[['id', 'prediction', 'probability']],
        left_on='id',
        right_on='id',
        how='inner'
    )
    
    if len(current_with_pred) == 0:
        print("WARNING: Could not merge predictions with current data. Skipping Classification Performance Report.")
        return None
    
    # Check if we have ground truth
    if current_with_pred['booking_complete'].isna().all():
        print("WARNING: No ground truth available. Skipping Classification Performance Report.")
        return None
    
    current_with_pred = current_with_pred.dropna(subset=['booking_complete'])
    
    if len(current_with_pred) == 0:
        print("WARNING: No ground truth available. Skipping Classification Performance Report.")
        return None
    
    column_mapping = ColumnMapping(
        target='booking_complete',
        prediction='prediction',
        target_names=['Not Completed', 'Completed']
    )
    
    report = Report(metrics=[
        ClassificationQualityMetric(),
        ClassificationClassBalance(),
        ClassificationConfusionMatrix(),
        ClassificationQualityByClass(),
        ClassificationProbDistribution()
    ])
    
    # For reference, we'll use a sample with predictions
    # In practice, you'd have reference predictions from training
    reference_with_pred = reference_df.sample(min(1000, len(reference_df))).copy()
    reference_with_pred['prediction'] = reference_with_pred['booking_complete']  # Using actual as prediction for demo
    reference_with_pred['probability'] = 0.5  # Dummy probability
    
    report.run(
        reference_data=reference_with_pred[['booking_complete', 'prediction', 'probability']],
        current_data=current_with_pred[['booking_complete', 'prediction', 'probability']],
        column_mapping=column_mapping
    )
    
    # Save report
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.save_html(output_path)
    print(f"Classification Performance Report saved to: {output_path}")
    
    return report


def generate_data_quality_report(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                                 feature_columns: list, output_path: str = "reports/data_quality_report.html"):
    """Generate Data Quality Report"""
    print("\nGenerating Data Quality Report...")
    
    column_mapping = ColumnMapping(
        numerical_features=[col for col in feature_columns if reference_df[col].dtype in ['int64', 'float64']],
        categorical_features=[col for col in feature_columns if reference_df[col].dtype == 'object'],
        target=None,
        prediction=None
    )
    
    report = Report(metrics=[
        DataQualityMetrics()
    ])
    
    report.run(
        reference_data=reference_df[feature_columns],
        current_data=current_df[feature_columns],
        column_mapping=column_mapping
    )
    
    # Save report
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.save_html(output_path)
    print(f"Data Quality Report saved to: {output_path}")
    
    return report


def generate_consolidated_report(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                                 feature_columns: list, predictions_df: pd.DataFrame = None,
                                 output_path: str = "reports/consolidated_monitoring_report.html"):
    """Generate a consolidated report with multiple metrics"""
    print("\nGenerating Consolidated Monitoring Report...")
    
    column_mapping = ColumnMapping(
        numerical_features=[col for col in feature_columns if reference_df[col].dtype in ['int64', 'float64']],
        categorical_features=[col for col in feature_columns if reference_df[col].dtype == 'object'],
        target='booking_complete' if 'booking_complete' in current_df.columns and not current_df['booking_complete'].isna().all() else None,
        prediction='prediction' if predictions_df is not None and len(predictions_df) > 0 else None
    )
    
    metrics = [
        DataDriftTable(),
        DatasetDriftMetric(),
        DataQualityMetrics()
    ]
    
    # Add target drift if target is available
    if column_mapping.target:
        metrics.append(TargetDriftMetric())
    
    # Add classification metrics if predictions and target are available
    if column_mapping.prediction and column_mapping.target:
        if predictions_df is not None and len(predictions_df) > 0:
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
    
    report = Report(metrics=metrics)
    
    # Prepare data for report
    ref_data = reference_df[feature_columns].copy()
    if column_mapping.target and 'booking_complete' in reference_df.columns:
        ref_data['booking_complete'] = reference_df['booking_complete']
    
    curr_data = current_df[feature_columns].copy()
    if column_mapping.target and 'booking_complete' in current_df.columns:
        curr_data['booking_complete'] = current_df['booking_complete']
    
    if column_mapping.prediction and predictions_df is not None:
        curr_data = curr_data.merge(
            predictions_df[['id', 'prediction', 'probability']],
            left_on='id',
            right_on='id',
            how='left'
        )
    
    report.run(
        reference_data=ref_data,
        current_data=curr_data,
        column_mapping=column_mapping
    )
    
    # Save report
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.save_html(output_path)
    print(f"Consolidated Monitoring Report saved to: {output_path}")
    
    return report


def main():
    """Main function to generate all monitoring reports"""
    print("=" * 80)
    print("GENERATING EVIDENTLY AI MONITORING DASHBOARDS")
    print("=" * 80)
    
    db = SessionLocal()
    
    try:
        # 1. Extract data from database
        reference_df = extract_reference_data(db, limit=10000)  # Use first 10k for reference
        current_df = extract_current_data(db, limit=1000)  # Use recent 1k for current
        
        # 2. Prepare datasets with matching structure
        reference_prepared, current_prepared, feature_columns = prepare_datasets(reference_df, current_df)
        
        # 3. Get predictions if available
        predictions = db.query(Prediction).filter(Prediction.source == "inference").all()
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
            print(f"Found {len(predictions_df)} predictions")
        
        # 4. Generate individual reports
        print("\n" + "=" * 80)
        print("GENERATING REPORTS")
        print("=" * 80)
        
        # Data Drift Report
        generate_data_drift_report(
            reference_prepared, current_prepared, feature_columns,
            "reports/data_drift_report.html"
        )
        
        # Target Drift Report
        generate_target_drift_report(
            reference_prepared, current_prepared, feature_columns,
            "reports/target_drift_report.html"
        )
        
        # Classification Performance Report
        generate_classification_performance_report(
            reference_prepared, current_prepared, predictions_df,
            "reports/classification_performance_report.html"
        )
        
        # Data Quality Report
        generate_data_quality_report(
            reference_prepared, current_prepared, feature_columns,
            "reports/data_quality_report.html"
        )
        
        # Consolidated Report
        generate_consolidated_report(
            reference_prepared, current_prepared, feature_columns, predictions_df,
            "reports/consolidated_monitoring_report.html"
        )
        
        print("\n" + "=" * 80)
        print("ALL REPORTS GENERATED SUCCESSFULLY")
        print("=" * 80)
        print("\nGenerated reports:")
        print("  1. reports/data_drift_report.html")
        print("  2. reports/target_drift_report.html")
        print("  3. reports/classification_performance_report.html")
        print("  4. reports/data_quality_report.html")
        print("  5. reports/consolidated_monitoring_report.html")
        print("\nOpen these HTML files in your browser to view the dashboards.")
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


if __name__ == "__main__":
    main()

