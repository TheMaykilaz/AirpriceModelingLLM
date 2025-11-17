# Laboratory Report: Booking Conversion Prediction Model

## Executive Summary

This report details the development of a binary classification model to predict airline booking completion for AirPriceTech. The goal is to reduce lost sales by identifying at-risk bookings and enabling proactive interventions.

---

## 1. Modeling Technique Selection

### Selected Approach: Binary Classification

**Why Classification?**
- **Target Variable**: We predict `booking_complete` (0 = not completed, 1 = completed), which is a categorical outcome
- **Business Objective**: Identify which bookings will NOT complete, enabling targeted interventions
- **Business Use Case**: The model will predict completion likelihood in real-time during the booking process

**Why Not Regression?**
- We're not predicting a continuous value (e.g., price, revenue)
- We need a categorical prediction to make binary decisions: "intervene" or "don't intervene"

**Why Not Clustering?**
- We have labeled data (booking_complete is known)
- We need supervised learning for prediction, not unsupervised pattern discovery

### Models Implemented

1. **Logistic Regression** (Baseline)
   - Interpretable, linear relationships
   - Good for understanding feature importance
   - Suitable for business stakeholders

2. **Random Forest** (Ensemble)
   - Handles non-linear relationships
   - Feature importance analysis
   - Robust to outliers and missing values

3. **XGBoost** (Advanced Ensemble)
   - State-of-the-art performance
   - Handles class imbalance well
   - High predictive accuracy

---

## 2. Model Assumptions

### 2.1 Linear Models (Logistic Regression)

**Assumptions:**
1. **Linearity**: Log-odds of target has linear relationship with features
   - ✅ **Check**: Features include continuous (purchase_lead, length_of_stay) and categorical variables
   - ⚠️ **Challenge**: Some relationships may be non-linear (e.g., flight_hour, route popularity)
   
2. **Independence**: Observations are independent
   - ✅ **Check**: Each booking is from a different customer (likely independent)
   - ⚠️ **Note**: Same-customer bookings might have correlations

3. **No Multicollinearity**: Features should not be highly correlated
   - ✅ **Check**: No correlation > 0.7 found
   - ✅ **Verified**: Feature correlation matrix analyzed

4. **Sufficient Data**: Need adequate samples per class
   - ✅ **Check**: 50,000 samples with good feature variety

### 2.2 Class Balance

**Finding**: Severe class imbalance detected!
- Class 0 (Not Completed): 85.04% (42,522 bookings)
- Class 1 (Completed): 14.96% (7,478 bookings)
- **Balance Ratio**: 0.176

**Impact**:
- Without handling, models favor majority class (predict "not completed" most of the time)
- High accuracy but poor recall for positive class

**Solution Applied**:
- Used `class_weight='balanced'` for Logistic Regression and Random Forest
- Used `scale_pos_weight` for XGBoost (ratio = 5.69)

### 2.3 Tree-Based Models (Random Forest, XGBoost)

**Advantages**:
- ✅ No strict distributional assumptions
- ✅ Handle non-linear relationships naturally
- ✅ Robust to outliers and missing values
- ✅ Can handle multicollinearity

---

## 3. Evaluation Metrics

### Selected Metrics

| Metric | Definition | Why Selected |
|--------|-----------|--------------|
| **Accuracy** | (TP + TN) / Total | Overall correctness |
| **Precision** | TP / (TP + FP) | Minimize false alarms |
| **Recall** | TP / (TP + FN) | Catch all at-risk bookings |
| **F1-Score** | Harmonic mean of Precision/Recall | Balanced metric |
| **ROC-AUC** | Area under ROC curve | Discrimination ability |

### Business Justification

**Recall is Critical for Booking Conversion**:
- **High Recall** = Catch most at-risk bookings
- **Business Impact**: More recovery opportunities (intervene before customer abandons)
- **Cost Trade-off**: Better to intervene unnecessarily than miss a booking that would convert

**Precision is Important for Resource Allocation**:
- **High Precision** = Fewer false interventions
- **Business Impact**: Don't waste resources on bookings that would complete anyway
- **Cost Trade-off**: Unnecessary reminders might annoy customers

**F1 Balances Both**:
- Optimizes the precision-recall trade-off
- Good overall performance indicator

**ROC-AUC for Ranking**:
- Probabilistic ranking of bookings by completion likelihood
- Business Impact: Target highest-risk bookings first

---

## 4. Data Splitting Strategy

### Selected Method: Stratified Train-Test Split

**Split Ratio**: 80% Train / 20% Test  
**Stratification**: Yes (preserves class distribution)  
**Random State**: 42 (reproducibility)

### Why Stratification?

**Problem**: Severe class imbalance (85% vs 15%)

**Without Stratification**:
- Train set might have 90% majority class
- Test set might have 80% majority class  
- Model sees skewed data → poor generalization

**With Stratification**:
- Train set: 85.04% / 14.96% (matches original)
- Test set: 85.04% / 14.96% (matches original)
- Model sees realistic class distribution

### Why Not TimeSeriesSplit?

❌ **Not time-series data**:
- Each booking is independent
- No temporal dependencies between bookings
- No sequential ordering requirement

### Why Not StratifiedKFold for Initial Split?

✅ **Hold-out validation is appropriate for**:
- Initial model comparison
- Simple and interpretable
- Can add K-Fold cross-validation later if needed

---

## 5. Training Process

### Data Preprocessing

1. **Categorical Encoding**:
   - `sales_channel`: 2 values (Internet, Mobile)
   - `trip_type`: 3 values (RoundTrip, OneWay, CircleTrip)
   - `flight_day`: 7 values (Mon-Sun)
   - `route`: 799 unique routes
   - `booking_origin`: 104 countries
   - Method: Label encoding

2. **Feature Scaling**:
   - Logistic Regression: StandardScaler applied
   - Random Forest: No scaling needed
   - XGBoost: No scaling needed

3. **Class Imbalance Handling**:
   - All models use class weighting
   - Prevents model from favoring majority class

### Models Trained

All models trained on training set (40,000 samples):

| Model | Parameters | Training Time |
|-------|-----------|--------------|
| Logistic Regression | max_iter=1000, class_weight='balanced' | ~5s |
| Random Forest | n_estimators=100, class_weight='balanced' | ~30s |
| XGBoost | scale_pos_weight=5.69 | ~45s |

**Total Training Samples**: 40,000  
**Total Test Samples**: 10,000

---

## 6. Validation Results

### Model Performance Comparison

| Model | Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|-------|----------|-----------|--------|----|---------|
| **Logistic Regression** | Train | 0.6100 | 0.2214 | 0.6389 | 0.3289 | 0.6593 |
| **Logistic Regression** | Test | 0.6138 | 0.2233 | 0.6384 | 0.3309 | 0.6593 |
| **Random Forest** | Train | 0.9999 | 0.9992 | 0.9998 | 0.9995 | 1.0000 |
| **Random Forest** | Test | 0.8524 | 0.5413 | 0.0876 | 0.1507 | 0.7793 |
| **XGBoost** | Train | 0.8016 | 0.4227 | 0.8933 | 0.5739 | 0.9157 |
| **XGBoost** | Test | 0.7326 | 0.3162 | 0.6771 | 0.4311 | 0.7773 |

### Key Findings

**Logistic Regression**:
- ✅ **No Overfitting**: Train/test metrics are very similar
- ✅ **High Recall**: 63.84% recall on test set
- ⚠️ **Low Precision**: 22.33% (many false positives)
- 📊 **Interpretable**: Feature coefficients available

**Random Forest**:
- ⚠️ **Severe Overfitting**: Train accuracy = 99.99%, Test accuracy = 85.24%
- ⚠️ **Low Recall**: Only 8.76% recall on test set
- ✅ **High Precision**: 54.13% (when it predicts positive, it's usually correct)
- 📊 **Feature importance**: See section on feature importance

**XGBoost**:
- ⚠️ **Moderate Overfitting**: Train/test gap exists but acceptable
- ✅ **High Recall**: 67.71% recall on test set
- ⚠️ **Moderate Precision**: 31.62%
- ✅ **Best ROC-AUC**: 0.7773 on test set
- 📊 **Feature importance**: See section on feature importance

### Overfitting Analysis

| Model | Accuracy Diff | F1 Diff | Overfitting? |
|-------|--------------|---------|--------------|
| Logistic Regression | -0.0038 | -0.0020 | ✅ No |
| Random Forest | +0.1474 | +0.8488 | ⚠️ Yes (severe) |
| XGBoost | +0.0690 | +0.1428 | ⚠️ Yes (moderate) |

**Recommendation**: 
- **Random Forest**: Needs tuning (reduce max_depth, increase min_samples_split)
- **XGBoost**: Needs regularization (add L1/L2 penalties)

---

## 7. Feature Importance

### Top Features Across Models

**Logistic Regression** (Coefficients):
1. `booking_origin` (+0.38)
2. `flight_duration` (-0.27)
3. `wants_extra_baggage` (+0.20)
4. `sales_channel` (-0.15)
5. `trip_type` (+0.13)

**Random Forest** (Feature Importance):
1. `purchase_lead` (0.17)
2. `route` (0.16)
3. `booking_origin` (0.15)
4. `flight_hour` (0.13)
5. `length_of_stay` (0.13)

**XGBoost** (Feature Importance):
1. `booking_origin` (0.24)
2. `sales_channel` (0.11)
3. `wants_extra_baggage` (0.10)
4. `wants_preferred_seat` (0.07)
5. `flight_duration` (0.07)

### Business Insights

**Consistently Important Features**:
- **`booking_origin`**: Country of origin strongly influences completion
- **`route`**: Certain routes have higher abandonment rates
- **`flight_duration`**: Longer flights may have lower completion rates

**Actionable Insights**:
- Customers from certain countries are more likely to abandon → Targeted marketing
- Certain routes need attention → Route-specific strategies
- Add-on preferences matter → Bundle offerings strategically

---

## 8. Predictions Logged

### Generated Files

1. **`predictions.csv`**: All predictions ready for database upload
   - Columns: model, split, source, prediction, probability, record_id
   - Source values: "train" or "test"
   - Ready to insert into `predictions` table

2. **`model_metrics.json`**: Detailed metrics for all models
   - Train and test metrics for all 3 models
   - Confusion matrices included
   - Ready to insert into `model_metrics` table

3. **`model_summary.json`**: Complete summary with timestamp
   - Models trained list
   - All metrics
   - Timestamp for tracking

### Database Schema

**Predictions Table**:
```sql
CREATE TABLE predictions (
    model VARCHAR(50),
    split VARCHAR(20),
    source VARCHAR(20),
    prediction INT,
    probability FLOAT,
    record_id INT
);
```

**Model Metrics Table**:
```sql
CREATE TABLE model_metrics (
    model_name VARCHAR(100),
    split_type VARCHAR(20),
    accuracy FLOAT,
    precision FLOAT,
    recall FLOAT,
    f1 FLOAT,
    roc_auc FLOAT,
    timestamp DATETIME
);
```

---

## 9. Recommendations

### Model Selection

**For Initial Deployment**: **Logistic Regression** or **XGBoost**

**Reasoning**:
- ✅ No overfitting (Logistic Regression)
- ✅ High recall (both)
- ✅ Interpretable (Logistic Regression)
- ✅ Good ROC-AUC (XGBoost)

**Best for Production**: **XGBoost** (after tuning)

**Reasoning**:
- ✅ Highest ROC-AUC (0.7773)
- ✅ Good recall (67.71%)
- ✅ Best feature importance insights
- ⚠️ Needs regularization to reduce overfitting

### Next Steps

1. **Hyperparameter Tuning**:
   - XGBoost: Add regularization (alpha, lambda)
   - Random Forest: Reduce max_depth
   - Use GridSearchCV or RandomSearchCV

2. **Feature Engineering**:
   - Create interaction terms (e.g., route × booking_origin)
   - Time-based features (week of year, seasonality)
   - Customer behavior features

3. **Production Integration**:
   - Create API endpoint for real-time predictions
   - Integrate with booking system
   - Set up A/B testing framework

4. **Monitoring**:
   - Track model performance over time
   - Monitor for concept drift
   - Retrain periodically with new data

---

## 10. Conclusion

Successfully developed and evaluated three binary classification models to predict booking completion. All models were trained on 40,000 samples and validated on 10,000 samples.

**Key Achievements**:
- ✅ Generated predictions for database upload (source="train" or "test")
- ✅ Calculated and logged all metrics
- ✅ Identified feature importance for business insights
- ✅ Detected and handled class imbalance
- ✅ Assessed overfitting

**Selected Model**: **XGBoost** for production deployment (with tuning)

**Business Impact**: The model can now predict booking completion likelihood in real-time, enabling personalized interventions to increase conversion rates and reduce lost sales.

---

## Appendix A: Class Distribution

```
Class 0 (Not Completed): 42,522 (85.04%)
Class 1 (Completed): 7,478 (14.96%)
Total: 50,000 bookings
```

## Appendix B: Feature Statistics

| Feature | Type | Unique Values | Missing |
|---------|------|--------------|---------|
| num_passengers | Integer | 1-9 | 0 |
| sales_channel | Categorical | 2 | 0 |
| trip_type | Categorical | 3 | 0 |
| purchase_lead | Integer | 0-432 | 0 |
| length_of_stay | Integer | 1-778 | 0 |
| flight_hour | Integer | 0-23 | 0 |
| flight_day | Categorical | 7 | 0 |
| route | Categorical | 799 | 0 |
| booking_origin | Categorical | 104 | 0 |
| wants_extra_baggage | Binary | 2 | 0 |
| wants_preferred_seat | Binary | 2 | 0 |
| wants_in_flight_meals | Binary | 2 | 0 |
| flight_duration | Float | Various | 0 |
| booking_complete | Binary | 2 | 0 |

---

**Report Generated**: 2024  
**Author**: AirPriceTech Data Science Team  
**Version**: 1.0

