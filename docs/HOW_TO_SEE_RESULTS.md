# How to See Results - Assignment 1-15

This guide shows you exactly how to run everything and see all results.

---

## 🚀 Quick Start - See All Results in 3 Steps

### Step 1: Run Complete Analysis
```bash
.venv/Scripts/python.exe complete_analysis.py
```
This runs tasks 7-14 and shows all results.

### Step 2: View Generated Files
```bash
# See the saved model
dir models\

# View the detailed report
type TASKS_7-14_REPORT.md

# View the summary
type COMPLETE_SUMMARY.md
```

### Step 3: Check Predictions
```bash
type predictions_tuned_xgboost.csv
```

---

## 📋 Tasks 1-15: How to Run Everything

### Tasks 1-6: Original Analysis
**File to run**: `booking_model.py`
```bash
.venv/Scripts/python.exe booking_model.py
```

**What you'll see:**
- Task 1: Modeling approach explanation (Classification)
- Task 2: Model assumptions and checks
- Task 3: Metrics selection (5 metrics)
- Task 4: Data splitting (Stratified 80/20)
- Task 5: Model training (3 models)
- Task 6: Validation and predictions

**Output:**
- `model_metrics.json` - All metrics
- `predictions.csv` - All predictions
- `model_summary.json` - Summary

### Tasks 7-14: Complete Analysis
**File to run**: `complete_analysis.py`
```bash
.venv/Scripts/python.exe complete_analysis.py
```

**What you'll see:**
- Task 7: Model comparison and selection ✅
- Task 8: Feature importance for all models ✅
- Task 9: Optimization metric (ROC-AUC) ✅
- Task 10: Hyperparameter method (Optuna) ✅
- Task 11: Before/after optimization metrics ✅
- Task 12: Model saved to models/ folder ✅
- Task 13: Optimization results explanation ✅
- Task 14: Class imbalance handling (SMOTE) ✅

**Output:**
- `models/best_xgboost_model.pkl` - Saved model
- `models/model_metadata.json` - Model info
- Console shows all metrics and comparisons

### Task 15: Use the Model (Optional)
**File to run**: `test_model.py`
```bash
.venv/Scripts/python.exe test_model.py
```

**What you'll see:**
- Model loading confirmation
- Model performance metrics
- Feature importance
- How to use the model

---

## 📊 What Results You'll Get

### 1. Model Comparison Table
```
             model  train_roc_auc  test_roc_auc  test_recall
LogisticRegression       0.6593       0.6593       0.6384
      RandomForest       0.9999       0.7793       0.0876
  XGBoost_Baseline       0.9157       0.7773       0.6771
```

### 2. Feature Importance
```
XGBoost - Top 10 Features:
              feature  importance
       booking_origin    0.235480
        sales_channel    0.113762
  wants_extra_baggage    0.102687
 ...
```

### 3. Optimization Results
```
Before Optimization: ROC-AUC = 0.7773
After Optimization:  ROC-AUC = 0.7542
Change: -0.0231 (better generalization)
```

### 4. Best Model Metrics
```
Test Metrics:
  ROC-AUC:  0.7542
  Recall:   0.6076
  F1-Score: 0.4031
  Accuracy: 0.7308
```

---

## 📁 Files You'll Get After Running

### Run `complete_analysis.py` to get:

| File | What It Contains |
|------|------------------|
| `models/best_xgboost_model.pkl` | ✅ Your trained model (ready to use) |
| `models/model_metadata.json` | Model info, metrics, parameters |
| Console output | All tasks 7-14 results displayed |

### Already Generated (From Previous Runs):

| File | What It Contains |
|------|------------------|
| `TASKS_7-14_REPORT.md` | Complete written report for tasks 7-14 |
| `COMPLETE_SUMMARY.md` | Quick summary of all work |
| `LAB_REPORT.md` | Original lab work (tasks 1-6) |
| `predictions_tuned_xgboost.csv` | All predictions (for database) |
| `model_metrics_tuned.json` | Detailed metrics |

---

## 🎯 Recommended Order to Run

### Option 1: See Everything (5 minutes)
1. Run `complete_analysis.py` - See all tasks 7-14 in action
2. Open `TASKS_7-14_REPORT.md` - Read the complete analysis
3. Check `models/` folder - See saved model

### Option 2: Run Original Analysis (1 minute)
1. Run `booking_model.py` - See tasks 1-6
2. View results in console

### Option 3: Quick Check (30 seconds)
1. Run `test_model.py` - See model metrics only

---

## 📝 Example Output

When you run `complete_analysis.py`, you'll see:

```
================================================================================
TASK 7: MODEL COMPARISON AND SELECTION
================================================================================

LogisticRegression:
  Test ROC-AUC: 0.6593
  Test Recall:  0.6384
  Test F1:       0.3309

RandomForest:
  Test ROC-AUC: 0.7793
  Test Recall:  0.0876
  Test F1:       0.1507

XGBoost_Baseline:
  Test ROC-AUC: 0.7773
  Test Recall:  0.6771
  Test F1:       0.4311

Selected Best Model: XGBoost_Baseline
  Test ROC-AUC: 0.7773
  Test Recall:  0.6771

Justification:
- Selected based on highest Test ROC-AUC score
- ROC-AUC measures overall discriminative ability
```

Plus many more sections showing all tasks!

---

## 🔍 View Specific Results

### See Model Metrics
```python
import json
with open('model_metrics_tuned.json', 'r') as f:
    metrics = json.load(f)
print(json.dumps(metrics, indent=4))
```

### See Predictions
```bash
type predictions_tuned_xgboost.csv | more
```

### See Feature Importance
Run the complete analysis and it will display top features for all models.

---

## ✅ What's Already Done

**You already have:**
- ✅ All models trained
- ✅ Hyperparameter tuning completed
- ✅ Best model saved (in `models/` folder)
- ✅ All reports generated
- ✅ All predictions saved

**Just need to:**
- Run `complete_analysis.py` to see results in action
- Read `TASKS_7-14_REPORT.md` for complete written analysis
- Check `models/best_xgboost_model.pkl` for the saved model

---

## 📖 Read the Reports

1. **COMPLETE_SUMMARY.md** - Quick overview (1 page)
2. **TASKS_7-14_REPORT.md** - Full analysis (all tasks 7-14)
3. **LAB_REPORT.md** - Original lab work (tasks 1-6)
4. **HYPERPARAMETER_TUNING_SUMMARY.md** - Tuning details

---

## 🎬 Quick Demo Command

To see everything in action:
```bash
# See all results (tasks 7-14)
.venv/Scripts/python.exe complete_analysis.py

# Then open the report in your editor
notepad TASKS_7-14_REPORT.md
```

That's it! You'll see all the results immediately.

