# Automated Monitoring Implementation

This document describes the automated monitoring implementation for the booking prediction model.

## Overview

Two automation options have been implemented:

1. **FastAPI Endpoint** (`/monitor`) - Generate dashboard on-demand via HTTP request
2. **Automated Script** (`automated_monitoring.py`) - Scheduled script for regular monitoring

## 1. FastAPI Endpoint Implementation

### Endpoint: `GET /monitor`

**Description**: Generates and returns an Evidently AI monitoring dashboard as HTML on request.

**Features**:
- Pulls reference data from `features` table
- Pulls current data from `inference_inputs` table
- Calls Evidently AI to generate dashboard
- Returns HTML dashboard directly in browser

**Usage**:

```bash
# View dashboard in browser
http://localhost:8000/monitor

# With custom parameters
http://localhost:8000/monitor?reference_limit=5000&current_limit=500
```

**Parameters**:
- `reference_limit` (default: 10000): Number of reference records
- `current_limit` (default: 1000): Number of current records

**Response**: HTML dashboard (interactive Evidently report)

### Endpoint: `GET /monitor/save`

**Description**: Generates and saves dashboard as HTML file.

**Usage**:

```bash
# Save with auto-generated filename
http://localhost:8000/monitor/save

# Save with custom filename
http://localhost:8000/monitor/save?filename=my_dashboard.html

# With custom parameters
http://localhost:8000/monitor/save?reference_limit=5000&current_limit=500&filename=dashboard_2024.html
```

**Parameters**:
- `reference_limit` (default: 10000): Number of reference records
- `current_limit` (default: 1000): Number of current records
- `filename` (optional): Custom filename (default: auto-generated with timestamp)

**Response**: JSON with file path and metadata

**Example Response**:
```json
{
  "message": "Dashboard saved successfully",
  "filepath": "reports/monitoring_dashboard_20241117_143022.html",
  "reference_records": 10000,
  "current_records": 500,
  "has_predictions": true
}
```

## 2. Automated Script Implementation

### Script: `automated_monitoring.py`

**Description**: Python script that regularly compares new data with benchmark and generates reports automatically.

**Features**:
- Extracts reference data from database
- Extracts recent inference data (configurable time window)
- Generates all Evidently reports
- Saves reports with timestamps
- Can be run manually or scheduled

**Usage**:

```bash
# Basic usage (default: last 24 hours)
python automated_monitoring.py

# Custom time window (last 48 hours)
python automated_monitoring.py --current-hours 48

# Custom limits
python automated_monitoring.py --reference-limit 5000 --current-limit 500

# Custom output directory
python automated_monitoring.py --reports-dir reports/daily
```

**Command-line Arguments**:
- `--reference-limit`: Number of reference records (default: 10000)
- `--current-hours`: Hours to look back for current data (default: 24)
- `--current-limit`: Maximum current records (default: 1000)
- `--reports-dir`: Directory to save reports (default: reports/automated)

**Output**:
- Reports saved to specified directory with timestamps
- Console output with progress and summary
- Exit code 0 on success, 1 on error

## 3. Scheduling Options

### Option A: Windows Task Scheduler

1. Open Task Scheduler
2. Create Basic Task
3. Set trigger (e.g., Daily at 2 AM)
4. Action: Start a program
5. Program: `python`
6. Arguments: `C:\path\to\automated_monitoring.py`
7. Start in: `C:\path\to\AirpriceModelingLLM`

### Option B: Linux/Mac Cron

Add to crontab (`crontab -e`):

```bash
# Run daily at 2 AM
0 2 * * * cd /path/to/AirpriceModelingLLM && python automated_monitoring.py

# Run every 6 hours
0 */6 * * * cd /path/to/AirpriceModelingLLM && python automated_monitoring.py

# Run weekly on Monday at 9 AM
0 9 * * 1 cd /path/to/AirpriceModelingLLM && python automated_monitoring.py
```

### Option C: Python Schedule Library

Create a scheduler script:

```python
import schedule
import time
from automated_monitoring import run_automated_monitoring

# Schedule daily at 2 AM
schedule.every().day.at("02:00").do(run_automated_monitoring)

# Schedule every 6 hours
schedule.every(6).hours.do(run_automated_monitoring)

while True:
    schedule.run_pending()
    time.sleep(60)
```

### Option D: Systemd Service (Linux)

Create `/etc/systemd/system/model-monitoring.service`:

```ini
[Unit]
Description=Model Monitoring Service
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/AirpriceModelingLLM
ExecStart=/usr/bin/python3 automated_monitoring.py
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable model-monitoring.service
sudo systemctl start model-monitoring.service
```

## 4. Implementation Details

### Data Extraction Process

1. **Reference Data**:
   - Queries `features` table
   - Uses first N records (ordered by ID)
   - Includes all features and target variable

2. **Current Data**:
   - Queries `inference_inputs` table
   - Filters by timestamp (last N hours)
   - Converts JSON input_data to DataFrame
   - Attempts to match with predictions

3. **Predictions**:
   - Queries `predictions` table
   - Filters by source="inference" and timestamp
   - Merges with current data for performance metrics

### Report Generation Process

1. **Data Preparation**:
   - Ensures matching structure
   - Handles missing columns
   - Matches data types

2. **Evidently Processing**:
   - Creates ColumnMapping
   - Builds metrics list based on available data
   - Generates reports

3. **Output**:
   - HTML files saved to reports directory
   - Timestamped filenames
   - Interactive dashboards

## 5. Monitoring Workflow

### Daily Monitoring Workflow

1. **Automated Script Runs** (scheduled)
   - Extracts last 24 hours of inference data
   - Compares with reference data
   - Generates all reports
   - Saves to `reports/automated/`

2. **Review Reports** (manual)
   - Open HTML files in browser
   - Review drift and performance metrics
   - Use analysis template to document findings

3. **Take Action** (if needed)
   - Retrain model if significant drift detected
   - Investigate data quality issues
   - Update monitoring thresholds

### On-Demand Monitoring

1. **Access Endpoint**:
   - Navigate to `http://localhost:8000/monitor`
   - Or use `/monitor/save` to save file

2. **Review Dashboard**:
   - Interactive HTML dashboard
   - All metrics in one view

## 6. Alerting (Optional Enhancement)

You can extend the automation to send alerts:

```python
def send_alert(message, severity="warning"):
    """Send alert via email, Slack, etc."""
    # Implement your alerting logic
    pass

# In automated_monitoring.py, after generating reports:
if significant_drift_detected:
    send_alert("Data drift detected in features: X, Y, Z", "high")

if performance_degraded:
    send_alert("Model performance decreased by X%", "critical")
```

## 7. Best Practices

1. **Regular Monitoring**: Run automated script daily or every 6 hours
2. **Review Reports**: Check reports within 24 hours of generation
3. **Document Findings**: Use analysis template for each review
4. **Set Thresholds**: Define drift thresholds for automated alerts
5. **Version Control**: Keep track of when model was last retrained
6. **Archive Reports**: Keep historical reports for trend analysis

## 8. Troubleshooting

### No Current Data Available
- **Issue**: Script reports no inference data
- **Solution**: Ensure API is receiving requests, check database

### Missing Predictions
- **Issue**: Performance reports not generated
- **Solution**: Ensure predictions are being saved to database

### Import Errors
- **Issue**: Evidently not found
- **Solution**: `pip install evidently>=0.4.0`

### Database Connection Errors
- **Issue**: Cannot connect to database
- **Solution**: Check database path and permissions

## 9. Demonstration

### Manual Run Demonstration

```bash
# 1. Run automated monitoring
cd AirpriceModelingLLM
python automated_monitoring.py --current-hours 24

# Output:
# ================================================================================
# AUTOMATED MONITORING - 2024-11-17 14:30:22
# ================================================================================
# 
# [1/5] Extracting reference data...
# ✓ Extracted 10000 reference records
# 
# [2/5] Extracting current data (last 24 hours)...
# ✓ Extracted 500 current records
# 
# [3/5] Preparing datasets...
# ✓ Datasets prepared
# 
# [4/5] Extracting predictions...
# ✓ Found 500 predictions
# 
# [5/5] Generating reports...
# ✓ Data Drift Report generated
# ✓ Target Drift Report generated
# ✓ Classification Performance Report generated
# ✓ Data Quality Report generated
# ✓ Consolidated Report generated
# 
# ================================================================================
# MONITORING COMPLETE
# ================================================================================
# 
# Generated 5 reports:
#   - reports/automated/data_drift_20241117_143022.html
#   - reports/automated/target_drift_20241117_143022.html
#   - reports/automated/classification_performance_20241117_143022.html
#   - reports/automated/data_quality_20241117_143022.html
#   - reports/automated/consolidated_20241117_143022.html
```

### API Endpoint Demonstration

```bash
# 1. Start FastAPI server
uvicorn app.main:app --reload

# 2. Open browser to view dashboard
http://localhost:8000/monitor

# 3. Or save dashboard via API
curl "http://localhost:8000/monitor/save?filename=daily_report.html"
```

## Summary

Both automation options are fully functional:
- ✅ FastAPI endpoint for on-demand dashboard generation
- ✅ Automated script for scheduled monitoring
- ✅ HTML dashboard files generated and saved
- ✅ Comprehensive documentation and analysis templates

The implementation pulls data from the database, calls Evidently AI, and generates/saves HTML dashboards as required.

