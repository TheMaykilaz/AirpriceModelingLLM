# Complete Monitoring Solution - Quick Reference

## Overview

This project includes a complete model monitoring solution with:
1. ✅ Data preparation from database
2. ✅ Evidently AI dashboard generation
3. ✅ FastAPI endpoint for on-demand monitoring
4. ✅ Automated monitoring script
5. ✅ Analysis templates and documentation

---

## Quick Start

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Generate Dashboard (Manual)

```bash
python generate_monitoring_dashboard.py
```

Reports will be saved in `reports/` directory.

### 3. Access Dashboard via API

Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```

Then visit:
- **View Dashboard**: http://localhost:8000/monitor
- **Save Dashboard**: http://localhost:8000/monitor/save

### 4. Run Automated Monitoring

```bash
python automated_monitoring.py
```

---

## Files Overview

### Core Scripts

- **`generate_monitoring_dashboard.py`** - Main script to generate all reports
- **`automated_monitoring.py`** - Automated script for scheduled monitoring
- **`app/monitor.py`** - FastAPI endpoint for on-demand dashboard generation

### Documentation

- **`MONITORING_README.md`** - Detailed monitoring documentation
- **`MONITORING_SETUP.md`** - Quick start guide
- **`AUTOMATION_README.md`** - Automation implementation details
- **`ANALYSIS_TEMPLATE.md`** - Template for analyzing results
- **`LAB_CONCLUSION.md`** - Template for lab conclusion and analysis

---

## Generated Reports

All reports are saved as HTML files:

1. **Data Drift Report** - Detects changes in input data distribution
2. **Target Drift Report** - Detects changes in target distribution
3. **Classification Performance Report** - Model performance metrics
4. **Data Quality Report** - Data quality checks
5. **Consolidated Report** - All metrics in one dashboard

---

## Analysis Workflow

1. **Generate Reports**: Run monitoring script or access API endpoint
2. **Review Dashboards**: Open HTML files in browser
3. **Document Findings**: Use `ANALYSIS_TEMPLATE.md` or `LAB_CONCLUSION.md`
4. **Take Action**: Follow recommendations in analysis

---

## API Endpoints

- `GET /monitor` - Generate and view dashboard
- `GET /monitor/save` - Generate and save dashboard to file
- `GET /schema` - View database structure
- `POST /train-model` - Train the model
- `POST /predict` - Make predictions

---

## Automation Options

### Option 1: FastAPI Endpoint
- Access via HTTP: `http://localhost:8000/monitor`
- No scheduling needed, on-demand generation

### Option 2: Automated Script
- Run manually: `python automated_monitoring.py`
- Schedule via cron/Task Scheduler
- See `AUTOMATION_README.md` for details

---

## Analysis Requirements

When analyzing the dashboard, address:

1. ✅ **Data Drift Detection** - Has drift been detected?
2. ✅ **Feature Deviations** - Which features have largest deviations?
3. ✅ **Target Distribution** - Has class proportion changed?
4. ✅ **Performance Degradation** - Are there signs of degradation?
5. ✅ **Model Update** - Does situation require model updating?

Use `LAB_CONCLUSION.md` template to document your analysis.

---

## Support

For detailed information, see:
- `MONITORING_README.md` - Full monitoring documentation
- `AUTOMATION_README.md` - Automation details
- `ANALYSIS_TEMPLATE.md` - Analysis guide

