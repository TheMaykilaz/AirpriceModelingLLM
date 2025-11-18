# Model Monitoring Dashboard with Evidently AI

This script generates comprehensive monitoring dashboards using Evidently AI to track model performance, data drift, and data quality.

## Overview

The monitoring dashboard script:
1. **Extracts data** from the database:
   - **Reference data**: Training data from the `features` table
   - **Current data**: API requests from the `inference_inputs` table
2. **Prepares datasets** with matching structure (same columns, data types)
3. **Generates reports** using Evidently AI:
   - Data Drift Report
   - Target Drift Report (if ground truth available)
   - Classification Performance Report (if predictions and ground truth available)
   - Data Quality Report
   - Consolidated Report (all metrics in one dashboard)
4. **Saves reports** as HTML files in the `reports/` directory

## Installation

1. Install Evidently AI:
```bash
python -m pip install evidently>=0.4.0
```

Or install all requirements:
```bash
python -m pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the script to generate all monitoring reports:

```bash
cd AirpriceModelingLLM
python generate_monitoring_dashboard.py
```

### What the Script Does

1. **Data Extraction**:
   - Extracts up to 10,000 records from `features` table as reference data
   - Extracts up to 1,000 records from `inference_inputs` table as current data
   - Attempts to match predictions with inference inputs for performance metrics

2. **Data Preparation**:
   - Ensures both datasets have the same structure
   - Matches column names and data types
   - Handles missing columns gracefully

3. **Report Generation**:
   - Creates 5 HTML reports in the `reports/` directory
   - Each report can be opened in a web browser

## Generated Reports

### 1. Data Drift Report (`reports/data_drift_report.html`)

**Purpose**: Detects changes in the distribution of input features between reference and current data.

**Metrics**:
- Data Drift Table: Shows drift status for each feature
- Dataset Drift: Overall dataset drift detection

**Use Case**: Identify if input data distribution has changed, which may affect model performance.

### 2. Target Drift Report (`reports/target_drift_report.html`)

**Purpose**: Detects changes in the target variable distribution.

**Metrics**:
- Target Drift: Compares target distribution between reference and current data

**Requirements**: Ground truth (actual target values) must be available in current data.

**Use Case**: Identify if the target distribution has shifted, indicating changes in the problem domain.

### 3. Classification Performance Report (`reports/classification_performance_report.html`)

**Purpose**: Evaluates classification model performance metrics.

**Metrics**:
- Classification Quality: Accuracy, Precision, Recall, F1-score
- Class Balance: Distribution of predicted classes
- Confusion Matrix: True/False Positives/Negatives
- Quality by Class: Performance metrics per class
- Probability Distribution: Distribution of prediction probabilities

**Requirements**: 
- Model predictions must be available
- Ground truth (actual target values) must be available

**Use Case**: Monitor model performance over time and detect performance degradation.

### 4. Data Quality Report (`reports/data_quality_report.html`)

**Purpose**: Basic data quality checks.

**Metrics**:
- Missing values analysis
- Unique values count
- Data type consistency
- Basic statistics

**Use Case**: Identify data quality issues that may affect model performance.

### 5. Consolidated Report (`reports/consolidated_monitoring_report.html`)

**Purpose**: All monitoring metrics in a single dashboard.

**Contains**: All available metrics from the above reports in one place.

**Use Case**: Quick overview of all monitoring aspects.

## Report Structure

Each report includes:
- **Summary**: High-level overview of findings
- **Detailed Metrics**: Feature-by-feature analysis
- **Visualizations**: Charts and graphs for easy interpretation
- **Drift Detection**: Clear indicators of data drift
- **Recommendations**: Suggestions based on findings

## Data Requirements

### Reference Data (from `features` table)
- All feature columns
- Target variable (`booking_complete`)
- Timestamp

### Current Data (from `inference_inputs` table)
- All feature columns (matching reference structure)
- Timestamp
- Optional: Ground truth (if available)

### Predictions (from `predictions` table)
- Prediction values
- Prediction probabilities
- Linked to inference inputs (for performance metrics)

## Customization

### Adjust Data Limits

Edit the `main()` function to change the number of records:

```python
reference_df = extract_reference_data(db, limit=10000)  # Change limit
current_df = extract_current_data(db, limit=1000)  # Change limit
```

### Select Specific Reports

Comment out unwanted report generation in the `main()` function:

```python
# generate_target_drift_report(...)  # Skip this report
```

### Customize Feature Columns

Modify the `feature_columns` list in `prepare_datasets()`:

```python
feature_columns = [
    'num_passengers', 'sales_channel', ...  # Add/remove columns
]
```

## Troubleshooting

### No Current Data Available

If no inference inputs are found, the script will:
- Use a sample from reference data for demonstration
- Generate reports with warnings
- Still produce valid reports for testing

### Missing Ground Truth

Reports that require ground truth will be skipped with a warning:
- Target Drift Report
- Classification Performance Report

### Missing Predictions

Classification Performance Report will be skipped if predictions are not available.

### Column Mismatch

The script handles missing columns by:
- Filling with None/NaN
- Warning about missing columns
- Continuing with available columns

## Output

All reports are saved as HTML files in the `reports/` directory:

```
reports/
├── data_drift_report.html
├── target_drift_report.html
├── classification_performance_report.html
├── data_quality_report.html
└── consolidated_monitoring_report.html
```

Open any HTML file in a web browser to view the interactive dashboard.

## Integration with CI/CD

You can integrate this script into your monitoring pipeline:

```bash
# Run daily/weekly monitoring
python generate_monitoring_dashboard.py

# Check for drift (exit code 1 if drift detected)
# Add custom logic to alert on drift
```

## Next Steps

1. **Schedule Regular Runs**: Set up a cron job or scheduled task to run monitoring regularly
2. **Set Up Alerts**: Add logic to detect significant drift and send alerts
3. **Track Over Time**: Save reports with timestamps to track changes over time
4. **Custom Metrics**: Add custom Evidently metrics specific to your use case

## References

- [Evidently AI Documentation](https://docs.evidentlyai.com/)
- [Evidently AI GitHub](https://github.com/evidentlyai/evidently)

