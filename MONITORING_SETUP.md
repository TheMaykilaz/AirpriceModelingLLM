# Quick Start: Model Monitoring Dashboard

## Installation

1. Install Evidently AI:
```bash
python -m pip install evidently>=0.4.0
```

## Usage

Run the monitoring dashboard script:

```bash
cd AirpriceModelingLLM
python generate_monitoring_dashboard.py
```

## What It Does

1. **Extracts Data**:
   - Reference: Training data from `features` table (up to 10,000 records)
   - Current: API requests from `inference_inputs` table (up to 1,000 records)

2. **Prepares Data**:
   - Ensures both datasets have the same structure
   - Matches column names and data types
   - Handles missing columns

3. **Generates Reports** (saved as HTML in `reports/` directory):
   - `data_drift_report.html` - Detects changes in input data distribution
   - `target_drift_report.html` - Detects changes in target distribution (if ground truth available)
   - `classification_performance_report.html` - Model performance metrics (if predictions + ground truth available)
   - `data_quality_report.html` - Data quality checks
   - `consolidated_monitoring_report.html` - All metrics in one dashboard

## Viewing Reports

Open any HTML file in the `reports/` directory with your web browser.

## Requirements

- Database must be initialized with data
- For best results, make some predictions via the API first to populate `inference_inputs` table

## Notes

- If no inference inputs are found, the script uses a sample from reference data for demonstration
- Reports requiring ground truth will be skipped if not available
- All reports are interactive HTML dashboards

