# Monitoring Dashboard Analysis Template

Use this template to document your analysis of the Evidently AI monitoring dashboards.

## Date of Analysis
**Date**: _______________
**Dashboard Generated**: _______________

---

## 1. Data Drift Detection

### Overall Dataset Drift
- [ ] **No drift detected** - Data distribution is stable
- [ ] **Drift detected** - Significant changes in data distribution

**Summary**: 
_Describe whether overall dataset drift was detected and the severity._

---

### Feature-Level Drift Analysis

#### Features with Largest Deviations

| Feature Name | Drift Status | Deviation Level | Notes |
|-------------|--------------|-----------------|-------|
|              |              |                 |       |
|              |              |                 |       |
|              |              |                 |       |

**Top 3 Features with Largest Deviations**:

1. **Feature**: _______________
   - **Deviation**: _______________
   - **Impact**: _______________
   - **Action Required**: _______________

2. **Feature**: _______________
   - **Deviation**: _______________
   - **Impact**: _______________
   - **Action Required**: _______________

3. **Feature**: _______________
   - **Deviation**: _______________
   - **Impact**: _______________
   - **Action Required**: _______________

**Analysis**:
_Describe which features show the most significant drift and why this might be happening._

---

## 2. Target Drift Analysis

### Class Distribution Changes

**Reference Data Class Distribution**:
- Class 0 (Not Completed): _____%
- Class 1 (Completed): _____%

**Current Data Class Distribution**:
- Class 0 (Not Completed): _____%
- Class 1 (Completed): _____%

### Has the Proportion of Classes Changed?

- [ ] **No significant change** - Class proportions remain stable
- [ ] **Minor change** - Small shift in class proportions (< 5%)
- [ ] **Significant change** - Major shift in class proportions (> 5%)

**Summary**:
_Describe whether the target distribution has changed and the implications._

**Analysis**:
_Explain what might be causing the change in class proportions and whether this is expected._

---

## 3. Model Performance Analysis

### Classification Performance Metrics

**Reference Performance**:
- Accuracy: _____
- Precision: _____
- Recall: _____
- F1-Score: _____
- ROC-AUC: _____

**Current Performance**:
- Accuracy: _____
- Precision: _____
- Recall: _____
- F1-Score: _____
- ROC-AUC: _____

### Performance Changes

| Metric | Reference | Current | Change | Status |
|--------|-----------|---------|--------|--------|
| Accuracy | | | | |
| Precision | | | | |
| Recall | | | | |
| F1-Score | | | | |
| ROC-AUC | | | | |

### Are There Signs of Model Performance Degradation?

- [ ] **No degradation** - Performance is stable or improved
- [ ] **Minor degradation** - Small decrease in performance (< 3%)
- [ ] **Significant degradation** - Major decrease in performance (> 3%)

**Summary**:
_Describe whether model performance has degraded and identify which metrics are affected._

**Analysis**:
_Explain potential causes of performance degradation and correlation with data drift._

---

## 4. Data Quality Assessment

### Missing Values
- [ ] **No issues** - No missing values detected
- [ ] **Minor issues** - Some missing values (< 5%)
- [ ] **Major issues** - Significant missing values (> 5%)

**Details**:
_List features with missing values and percentages._

### Data Type Consistency
- [ ] **Consistent** - All data types match expected types
- [ ] **Inconsistencies found** - Some data type mismatches

**Details**:
_Describe any data type inconsistencies._

### Unique Values
- [ ] **Normal** - Unique value counts are as expected
- [ ] **Anomalies** - Unexpected unique value counts

**Details**:
_Describe any anomalies in unique value counts._

---

## 5. Recommendations and Actions

### Does the Situation Require Model Updating?

- [ ] **No update needed** - Model performance is stable
- [ ] **Monitor closely** - Minor issues detected, continue monitoring
- [ ] **Update recommended** - Significant drift or degradation detected
- [ ] **Immediate update required** - Critical issues detected

### Recommended Actions

1. **Immediate Actions** (if any):
   - 
   - 
   - 

2. **Short-term Actions** (next 1-2 weeks):
   - 
   - 
   - 

3. **Long-term Actions** (next month):
   - 
   - 
   - 

### Model Retraining Decision

**Decision**: [ ] Retrain Now | [ ] Schedule Retraining | [ ] Continue Monitoring

**Rationale**:
_Explain the reasoning behind the retraining decision._

**Retraining Plan** (if applicable):
- Target date: _______________
- Data to use: _______________
- Expected improvements: _______________

---

## 6. Summary and Conclusions

### Key Findings

1. 
2. 
3. 

### Overall Assessment

_Provide a comprehensive summary of the monitoring results, including:_
- _Main issues identified_
- _Root causes (if known)_
- _Business impact_
- _Next steps_

### Risk Level

- [ ] **Low Risk** - System is stable, no immediate action needed
- [ ] **Medium Risk** - Some concerns, monitoring required
- [ ] **High Risk** - Significant issues, action required soon
- [ ] **Critical Risk** - Immediate action required

---

## 7. Additional Notes

_Any additional observations, questions, or concerns:_




---

## Next Review Date

**Scheduled Next Review**: _______________

**Reviewer**: _______________

**Approved By**: _______________

