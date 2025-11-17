"""
Automated monitoring script that regularly compares new data with benchmark
and generates Evidently AI reports automatically.

This script can be run:
- Manually
- Via cron job / scheduled task
- As a background service
"""
import pandas as pd
import json
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models import Feature, InferenceInput, Prediction
from datetime import datetime, timedelta
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_monitoring_dashboard import (
    extract_reference_data,
    extract_current_data,
    prepare_datasets,
    generate_data_drift_report,
    generate_target_drift_report,
    generate_classification_performance_report,
    generate_data_quality_report,
    generate_consolidated_report
)


def get_recent_inference_data(db: Session, hours: int = 24):
    """
    Get inference data from the last N hours
    
    Args:
        db: Database session
        hours: Number of hours to look back
    
    Returns:
        DataFrame with recent inference data
    """
    cutoff_time = datetime.now() - timedelta(hours=hours)
    
    inference_inputs = db.query(InferenceInput).filter(
        InferenceInput.timestamp >= cutoff_time
    ).order_by(InferenceInput.timestamp.desc()).all()
    
    if len(inference_inputs) == 0:
        return None
    
    data = []
    for inp in inference_inputs:
        record = inp.input_data.copy() if isinstance(inp.input_data, dict) else json.loads(inp.input_data)
        record['timestamp'] = inp.timestamp
        record['id'] = inp.id
        data.append(record)
    
    return pd.DataFrame(data)


def run_automated_monitoring(
    reference_limit: int = 10000,
    current_hours: int = 24,
    current_limit: int = 1000,
    save_reports: bool = True,
    reports_dir: str = "reports/automated"
):
    """
    Run automated monitoring and generate reports
    
    Args:
        reference_limit: Number of reference records to use
        current_hours: Number of hours to look back for current data
        current_limit: Maximum number of current records to use
        save_reports: Whether to save reports to files
        reports_dir: Directory to save reports
    """
    print("=" * 80)
    print(f"AUTOMATED MONITORING - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    db = SessionLocal()
    
    try:
        # Extract reference data
        print("\n[1/5] Extracting reference data...")
        reference_df = extract_reference_data(db, limit=reference_limit)
        print(f"✓ Extracted {len(reference_df)} reference records")
        
        # Extract current data (recent inference inputs)
        print(f"\n[2/5] Extracting current data (last {current_hours} hours)...")
        current_df = get_recent_inference_data(db, hours=current_hours)
        
        if current_df is None or len(current_df) == 0:
            print(f"⚠ No inference data found in the last {current_hours} hours")
            print("  Using sample from reference data for demonstration")
            current_df = None
        else:
            if len(current_df) > current_limit:
                current_df = current_df.head(current_limit)
            print(f"✓ Extracted {len(current_df)} current records")
        
        # Prepare datasets
        print("\n[3/5] Preparing datasets...")
        reference_prepared, current_prepared, feature_columns = prepare_datasets(reference_df, current_df)
        print("✓ Datasets prepared")
        
        # Get predictions
        print("\n[4/5] Extracting predictions...")
        cutoff_time = datetime.now() - timedelta(hours=current_hours)
        predictions = db.query(Prediction).filter(
            Prediction.source == "inference",
            Prediction.timestamp >= cutoff_time
        ).limit(current_limit).all()
        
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
            print(f"✓ Found {len(predictions_df)} predictions")
        else:
            print("⚠ No predictions found")
        
        # Generate reports
        print("\n[5/5] Generating reports...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        reports_path = Path(reports_dir)
        reports_path.mkdir(parents=True, exist_ok=True)
        
        reports_generated = []
        
        # Data Drift Report
        try:
            report = generate_data_drift_report(
                reference_prepared, current_prepared, feature_columns,
                str(reports_path / f"data_drift_{timestamp}.html")
            )
            reports_generated.append(f"data_drift_{timestamp}.html")
            print("✓ Data Drift Report generated")
        except Exception as e:
            print(f"✗ Error generating Data Drift Report: {e}")
        
        # Target Drift Report
        try:
            report = generate_target_drift_report(
                reference_prepared, current_prepared, feature_columns,
                str(reports_path / f"target_drift_{timestamp}.html")
            )
            if report:
                reports_generated.append(f"target_drift_{timestamp}.html")
                print("✓ Target Drift Report generated")
        except Exception as e:
            print(f"⚠ Target Drift Report skipped: {e}")
        
        # Classification Performance Report
        try:
            report = generate_classification_performance_report(
                reference_prepared, current_prepared, predictions_df,
                str(reports_path / f"classification_performance_{timestamp}.html")
            )
            if report:
                reports_generated.append(f"classification_performance_{timestamp}.html")
                print("✓ Classification Performance Report generated")
        except Exception as e:
            print(f"⚠ Classification Performance Report skipped: {e}")
        
        # Data Quality Report
        try:
            report = generate_data_quality_report(
                reference_prepared, current_prepared, feature_columns,
                str(reports_path / f"data_quality_{timestamp}.html")
            )
            reports_generated.append(f"data_quality_{timestamp}.html")
            print("✓ Data Quality Report generated")
        except Exception as e:
            print(f"✗ Error generating Data Quality Report: {e}")
        
        # Consolidated Report
        try:
            report = generate_consolidated_report(
                reference_prepared, current_prepared, feature_columns, predictions_df,
                str(reports_path / f"consolidated_{timestamp}.html")
            )
            reports_generated.append(f"consolidated_{timestamp}.html")
            print("✓ Consolidated Report generated")
        except Exception as e:
            print(f"✗ Error generating Consolidated Report: {e}")
        
        # Summary
        print("\n" + "=" * 80)
        print("MONITORING COMPLETE")
        print("=" * 80)
        print(f"\nGenerated {len(reports_generated)} reports:")
        for report_file in reports_generated:
            print(f"  - {reports_path / report_file}")
        print(f"\nReports saved to: {reports_path.absolute()}")
        
        # Return summary for potential alerting
        return {
            "timestamp": timestamp,
            "reference_records": len(reference_prepared),
            "current_records": len(current_prepared),
            "reports_generated": reports_generated,
            "reports_path": str(reports_path.absolute())
        }
        
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        db.close()


def main():
    """Main function for command-line execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Automated Model Monitoring")
    parser.add_argument("--reference-limit", type=int, default=10000,
                       help="Number of reference records (default: 10000)")
    parser.add_argument("--current-hours", type=int, default=24,
                       help="Hours to look back for current data (default: 24)")
    parser.add_argument("--current-limit", type=int, default=1000,
                       help="Maximum current records (default: 1000)")
    parser.add_argument("--reports-dir", type=str, default="reports/automated",
                       help="Directory to save reports (default: reports/automated)")
    
    args = parser.parse_args()
    
    result = run_automated_monitoring(
        reference_limit=args.reference_limit,
        current_hours=args.current_hours,
        current_limit=args.current_limit,
        reports_dir=args.reports_dir
    )
    
    if result:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()

