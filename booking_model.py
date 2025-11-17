"""
AirPriceTech Booking Conversion Prediction Model
Author: AirPriceTech Data Science Team
Date: 2024

This script implements a classification model to predict booking completion.
It addresses the business problem of understanding what factors influence 
whether a booking will be completed to reduce lost sales and increase conversion rate.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ModelMetrics:
    """Class to store and manage model metrics"""
    def __init__(self):
        self.metrics = {}
    
    def add_metrics(self, model_name, metrics_dict):
        """Add metrics for a model"""
        self.metrics[model_name] = metrics_dict
    
    def save_to_file(self, filename='model_metrics.json'):
        """Save metrics to JSON file"""
        with open(filename, 'w') as f:
            json.dump(self.metrics, f, indent=4)
    
    def to_dataframe(self):
        """Convert metrics to DataFrame"""
        return pd.DataFrame(self.metrics).T


def load_and_analyze_data(filename='customer_booking.csv'):
    """
    Load and analyze the dataset
    """
    print("="*80)
    print("LOADING AND ANALYZING DATA")
    print("="*80)
    
    # Try different encodings
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    df = None
    for encoding in encodings:
        try:
            df = pd.read_csv(filename, encoding=encoding)
            print(f"Successfully loaded with encoding: {encoding}")
            break
        except UnicodeDecodeError:
            continue
    
    if df is None:
        raise ValueError("Could not read CSV file with any standard encoding")
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\nData types:")
    print(df.dtypes)
    
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    print(f"\nClass distribution (booking_complete):")
    print(df['booking_complete'].value_counts())
    print(f"Class balance: {df['booking_complete'].mean():.2%} completed bookings")
    
    return df


def preprocess_data(df):
    """
    Preprocess the data for modeling
    """
    print("\n" + "="*80)
    print("PREPROCESSING DATA")
    print("="*80)
    
    # Make a copy to avoid modifying original data
    data = df.copy()
    
    # Encode categorical variables
    categorical_cols = ['sales_channel', 'trip_type', 'flight_day', 'route', 'booking_origin']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le
        print(f"\n{col} - Number of unique values: {len(le.classes_)}")
    
    # Separate features and target
    X = data.drop('booking_complete', axis=1)
    y = data['booking_complete']
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"\nFeatures: {list(X.columns)}")
    
    return X, y, label_encoders


def explain_modeling_approach():
    """
    Task 1: Explain modeling approach and justify classification
    """
    print("\n" + "="*80)
    print("TASK 1: MODELING APPROACH SELECTION")
    print("="*80)
    
    explanation = """
    MODELING APPROACH: BINARY CLASSIFICATION
    
    WHY CLASSIFICATION IS APPROPRIATE:
    --------------------------------
    1. Target Variable: The business problem requires predicting booking_complete,
       which is a binary outcome (0 = not completed, 1 = completed).
    
    2. Business Objective: The goal is to identify which factors influence booking 
       completion and reduce lost sales. This is a classification problem where we 
       need to predict a categorical outcome.
    
    3. Use Case: The model will be used to:
       - Predict the likelihood of booking completion
       - Enable personalized tips or reminders to increase conversion
       - Identify at-risk bookings that may not be completed
    
    4. Alternative Approaches Considered:
       - REGRESSION: Not appropriate because we're not predicting a continuous value
         (e.g., revenue amount). We need to classify bookings as complete/not complete.
       - CLUSTERING: Not appropriate because we have a labeled target variable.
         We need supervised learning for prediction.
    
    RECOMMENDED MODELS:
    ------------------
    1. Logistic Regression: Baseline model, interpretable, good for understanding 
       feature importance (suitable for business stakeholders)
    
    2. Random Forest: Handles non-linear relationships, feature importance, 
       robust to outliers
    
    3. XGBoost: State-of-the-art ensemble method, handles class imbalance well,
       high predictive performance
    """
    print(explanation)
    
    return explanation


def explain_model_assumptions(X, y):
    """
    Task 2: Explain model assumptions and check data against them
    """
    print("\n" + "="*80)
    print("TASK 2: MODEL ASSUMPTIONS")
    print("="*80)
    
    assumptions_text = """
    MODEL ASSUMPTIONS:
    ------------------
    
    1. LINEARITY (for Logistic Regression):
       - Assumes linear relationship between features and log-odds of target
       - Check: Features include both continuous (purchase_lead, length_of_stay, etc.)
         and categorical variables (sales_channel, trip_type, etc.)
       - Linear relationships may not hold for all features
    
    2. INDEPENDENCE OF OBSERVATIONS:
       - Each booking should be independent
       - Check: Bookings from different customers are likely independent
       - Note: Bookings from same customer might have correlations
    
    3. NO MULTICOLLINEARITY (for Logistic Regression):
       - Features should not be highly correlated
       - Check: Some features like purchase_lead and length_of_stay might correlate
       - Random Forest and XGBoost handle multicollinearity better
    
    4. CLASS BALANCE:
       - Balanced classes are ideal (50/50 split)
       - Check: Our dataset may have class imbalance
       - Impact: Model may favor majority class without proper handling
    
    5. SUFFICIENT DATA:
       - Need enough samples for reliable predictions
       - Check: Dataset size and feature space
    
    6. RANDOM FOREST / XGBOOST SPECIFIC:
       - No strict assumptions about feature distributions
       - Can handle non-linear relationships
       - More robust to outliers
    """
    print(assumptions_text)
    
    # Check class balance
    print("\nCLASS BALANCE CHECK:")
    class_counts = y.value_counts()
    total = len(y)
    print(f"Class 0 (Not Completed): {class_counts[0]} ({100*class_counts[0]/total:.2f}%)")
    print(f"Class 1 (Completed): {class_counts[1]} ({100*class_counts[1]/total:.2f}%)")
    
    balance_ratio = min(class_counts) / max(class_counts)
    print(f"\nBalance ratio: {balance_ratio:.3f}")
    if balance_ratio < 0.3:
        print("WARNING: Severe class imbalance detected!")
        print("WARNING: Model may need class_weight adjustment or resampling")
    elif balance_ratio < 0.7:
        print("Note: Moderate class imbalance")
    else:
        print("OK: Good class balance")
    
    # Check for multicollinearity
    print("\n\nMULTICOLLINEARITY CHECK:")
    corr_matrix = X.corr()
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.7:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    if high_corr_pairs:
        print("High correlation pairs (>0.7):")
        for feat1, feat2, corr_val in high_corr_pairs:
            print(f"  {feat1} - {feat2}: {corr_val:.3f}")
    else:
        print("OK: No high correlations found between features")
    
    return assumptions_text


def choose_metrics():
    """
    Task 3: Choose and justify metrics for evaluation
    """
    print("\n" + "="*80)
    print("TASK 3: METRICS SELECTION")
    print("="*80)
    
    metrics_explanation = """
    SELECTED METRICS:
    -----------------
    
    1. ACCURACY: 
       - Definition: Percentage of correct predictions
       - Formula: (TP + TN) / (TP + TN + FP + FN)
       - Justification: Overall correctness of the model
       - Limitation: Can be misleading with imbalanced classes
    
    2. PRECISION:
       - Definition: Of all positive predictions, how many were actually positive?
       - Formula: TP / (TP + FP)
       - Justification: Important for business - minimizing false completions
       - Business Impact: Reduces unnecessary interventions
    
    3. RECALL (Sensitivity):
       - Definition: Of all actual positives, how many did we catch?
       - Formula: TP / (TP + FN)
       - Justification: Critical for catching at-risk bookings
       - Business Impact: Maximum booking recovery opportunities
    
    4. F1-SCORE:
       - Definition: Harmonic mean of Precision and Recall
       - Formula: 2 * (Precision * Recall) / (Precision + Recall)
       - Justification: Balanced metric that considers both precision and recall
       - Business Impact: Overall model performance balance
    
    5. ROC-AUC:
       - Definition: Area under ROC curve
       - Justification: Measures ability to distinguish between classes
       - Business Impact: Probabilistic ranking of bookings by completion likelihood
    
    WHY THESE METRICS FOR BOOKING CONVERSION:
    -----------------------------------------
    - Precision: Minimize false alarms (don't waste resources)
    - Recall: Catch all at-risk bookings (maximize recovery)
    - F1: Balance both concerns
    - ROC-AUC: Overall discrimination ability
    
    Business Context: It's better to have some false positives (intervene when not needed)
    than false negatives (miss bookings that would have converted with intervention).
    Therefore, RECALL is particularly important.
    """
    print(metrics_explanation)
    
    return ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']


def choose_data_split_strategy(y):
    """
    Task 4: Choose data splitting strategy and explain logic
    """
    print("\n" + "="*80)
    print("TASK 4: DATA SPLITTING STRATEGY")
    print("="*80)
    
    strategy_explanation = """
    SELECTED STRATEGY: STRATIFIED TRAIN-TEST SPLIT
    -----------------------------------------------
    
    DECISION: train_test_split with stratification
    
    JUSTIFICATION:
    -------------
    1. STRATIFICATION: Used because we have imbalanced classes
       - Ensures both train and test sets have similar class distributions
       - Prevents model from seeing skewed data in training
       - Critical for binary classification with class imbalance
    
    2. NOT TIME-SERIES: The data does not appear to be strictly time-sequential
       - Each booking is independent
       - No temporal dependencies between bookings
       - Therefore, TimeSeriesSplit is not needed
    
    3. NOT K-FOLD BY DEFAULT: Initial split for basic train/test
       - Simple hold-out validation for initial model comparison
       - Can add StratifiedKFold for cross-validation later if needed
    
    PROPOSED SPLIT:
    --------------
    - Train: 80%
    - Test: 20%
    - Stratified: Yes (preserves class distribution)
    - Random state: 42 (for reproducibility)
    """
    print(strategy_explanation)
    
    return True


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    """
    print("\n" + "="*80)
    print("SPLITTING DATA")
    print("="*80)
    
    # Use stratified split to handle class imbalance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Stratified to maintain class distribution
    )
    
    print(f"\nTraining set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"\nTraining class distribution:")
    print(y_train.value_counts())
    print(f"\nTest class distribution:")
    print(y_test.value_counts())
    
    return X_train, X_test, y_train, y_test


def train_models(X_train, y_train, source='train'):
    """
    Task 5: Train multiple models
    """
    print("\n" + "="*80)
    print(f"TASK 5: TRAINING MODELS (source={source})")
    print("="*80)
    
    models = {}
    
    # Initialize metrics storage
    metrics_collector = ModelMetrics()
    
    # Scale features for Logistic Regression
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    
    # Model 1: Logistic Regression
    print("\n" + "-"*80)
    print("MODEL 1: Logistic Regression")
    print("-"*80)
    lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    lr.fit(X_train_scaled, y_train)
    models['LogisticRegression'] = {'model': lr, 'scaler': scaler}
    print("OK: Logistic Regression trained")
    
    # Model 2: Random Forest
    print("\n" + "-"*80)
    print("MODEL 2: Random Forest")
    print("-"*80)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    rf.fit(X_train, y_train)
    models['RandomForest'] = {'model': rf, 'scaler': None}
    print("OK: Random Forest trained")
    
    # Model 3: XGBoost
    print("\n" + "-"*80)
    print("MODEL 3: XGBoost")
    print("-"*80)
    xgb_model = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False,
        scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1])  # Handle class imbalance
    )
    xgb_model.fit(X_train, y_train)
    models['XGBoost'] = {'model': xgb_model, 'scaler': None}
    print("OK: XGBoost trained")
    
    print("\n" + "="*80)
    print("ALL MODELS TRAINED SUCCESSFULLY")
    print("="*80)
    
    return models


def evaluate_model(model, scaler, X, y, model_name, metrics_collector):
    """
    Evaluate a single model and return predictions
    """
    # Scale if needed
    if scaler:
        X_scaled = scaler.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        X_final = X_scaled
    else:
        X_final = X
    
    # Make predictions
    y_pred = model.predict(X_final)
    y_proba = model.predict_proba(X_final)[:, 1]  # Probability of class 1
    
    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist()
    }
    
    # Store metrics
    metrics_collector.add_metrics(model_name, metrics)
    
    return y_pred, y_proba, metrics


def validate_models(models, X_train, y_train, X_test, y_test):
    """
    Task 6: Validate models on test and training samples
    """
    print("\n" + "="*80)
    print("TASK 6: VALIDATING MODELS")
    print("="*80)
    
    metrics_collector = ModelMetrics()
    all_predictions = {'train': {}, 'test': {}}
    
    for model_name, model_data in models.items():
        print("\n" + "="*80)
        print(f"VALIDATING {model_name}")
        print("="*80)
        
        model = model_data['model']
        scaler = model_data['scaler']
        
        # Train predictions
        print(f"\nEvaluating on TRAIN set...")
        y_pred_train, y_proba_train, metrics_train = evaluate_model(
            model, scaler, X_train, y_train, 
            f"{model_name}_train", metrics_collector
        )
        
        # Test predictions
        print(f"\nEvaluating on TEST set...")
        y_pred_test, y_proba_test, metrics_test = evaluate_model(
            model, scaler, X_test, y_test,
            f"{model_name}_test", metrics_collector
        )
        
        # Store predictions
        all_predictions['train'][model_name] = {
            'predictions': y_pred_train.tolist(),
            'probabilities': y_proba_train.tolist(),
            'source': 'train'
        }
        all_predictions['test'][model_name] = {
            'predictions': y_pred_test.tolist(),
            'probabilities': y_proba_test.tolist(),
            'source': 'test'
        }
        
        # Display results
        print(f"\n{model_name} - TRAIN METRICS:")
        print(f"  Accuracy:  {metrics_train['accuracy']:.4f}")
        print(f"  Precision: {metrics_train['precision']:.4f}")
        print(f"  Recall:    {metrics_train['recall']:.4f}")
        print(f"  F1-Score:  {metrics_train['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics_train['roc_auc']:.4f}")
        
        print(f"\n{model_name} - TEST METRICS:")
        print(f"  Accuracy:  {metrics_test['accuracy']:.4f}")
        print(f"  Precision: {metrics_test['precision']:.4f}")
        print(f"  Recall:    {metrics_test['recall']:.4f}")
        print(f"  F1-Score:  {metrics_test['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics_test['roc_auc']:.4f}")
        
        # Check for overfitting
        print(f"\nOverfitting check:")
        diff_accuracy = metrics_train['accuracy'] - metrics_test['accuracy']
        diff_f1 = metrics_train['f1'] - metrics_test['f1']
        print(f"  Accuracy diff (train-test): {diff_accuracy:.4f}")
        print(f"  F1 diff (train-test): {diff_f1:.4f}")
        if abs(diff_accuracy) > 0.1 or abs(diff_f1) > 0.1:
            print("  WARNING: Possible overfitting detected!")
        else:
            print("  OK: Model generalizes well")
    
    # Save metrics
    metrics_collector.save_to_file('model_metrics.json')
    
    # Display comparison table
    print("\n" + "="*80)
    print("MODEL COMPARISON TABLE")
    print("="*80)
    metrics_df = metrics_collector.to_dataframe()
    print(metrics_df)
    
    # Save predictions to database format (CSV for now)
    print("\n" + "="*80)
    print("SAVING PREDICTIONS")
    print("="*80)
    
    # Prepare predictions for database
    predictions_data = []
    for split in ['train', 'test']:
        for model_name in all_predictions[split]:
            data = all_predictions[split][model_name]
            for i, (pred, prob) in enumerate(zip(data['predictions'], data['probabilities'])):
                predictions_data.append({
                    'model': model_name,
                    'split': split,
                    'source': data['source'],
                    'prediction': pred,
                    'probability': prob,
                    'record_id': i
                })
    
    predictions_df = pd.DataFrame(predictions_data)
    predictions_df.to_csv('predictions.csv', index=False)
    print("OK: Predictions saved to predictions.csv")
    
    # Create a model metrics summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'models_trained': list(models.keys()),
        'metrics': metrics_collector.metrics
    }
    
    with open('model_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    print("OK: Model summary saved to model_summary.json")
    
    return metrics_collector, all_predictions


def get_feature_importance(models, X_train):
    """
    Display feature importance for tree-based models
    """
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE")
    print("="*80)
    
    for model_name, model_data in models.items():
        model = model_data['model']
        
        if hasattr(model, 'feature_importances_'):
            print(f"\n{model_name} - Top 10 Most Important Features:")
            importances = model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(feature_importance.head(10).to_string(index=False))
        elif hasattr(model, 'coef_'):
            print(f"\n{model_name} - Top 10 Features by Coefficient:")
            coef = model.coef_[0]
            feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'coefficient': coef
            }).sort_values('coefficient', key=abs, ascending=False)
            
            print(feature_importance.head(10).to_string(index=False))


def main():
    """
    Main execution function
    """
    print("\n" + "="*80)
    print("AIRPRICETECH BOOKING CONVERSION PREDICTION MODEL")
    print("="*80)
    print("\nBusiness Problem: Predict booking completion to reduce lost sales")
    print("Approach: Binary classification with multiple algorithms")
    print("\n")
    
    # Load and analyze data
    df = load_and_analyze_data('customer_booking.csv')
    
    # Preprocess data
    X, y, label_encoders = preprocess_data(df)
    
    # Explain modeling approach
    explain_modeling_approach()
    
    # Explain assumptions
    explain_model_assumptions(X, y)
    
    # Choose metrics
    choose_metrics()
    
    # Explain data splitting strategy
    choose_data_split_strategy(y)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Train models
    models = train_models(X_train, y_train)
    
    # Validate models
    metrics_collector, predictions = validate_models(models, X_train, y_train, X_test, y_test)
    
    # Display feature importance
    get_feature_importance(models, X_train)
    
    # Final summary
    print("\n" + "="*80)
    print("TRAINING AND VALIDATION COMPLETE")
    print("="*80)
    print("\nGenerated files:")
    print("  - model_metrics.json: Detailed metrics for all models")
    print("  - model_summary.json: Complete summary with timestamp")
    print("  - predictions.csv: All predictions for database upload")
    print("\nNext steps:")
    print("  1. Review model metrics to select best model")
    print("  2. Upload predictions.csv to database (source='train' or 'test')")
    print("  3. Integrate best model into booking system")
    print("  4. Monitor model performance in production")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

