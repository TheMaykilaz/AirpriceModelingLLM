"""
Enhanced XGBoost Model with Hyperparameter Tuning
AirPriceTech Booking Conversion Prediction

Features:
- GridSearchCV for hyperparameter tuning
- SMOTE for class balancing
- Model persistence (.pkl)
- Enhanced evaluation metrics
- Feature importance analysis
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def load_data(filename='customer_booking.csv'):
    """Load the booking data"""
    print("="*80)
    print("LOADING DATA")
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
        raise ValueError("Could not read CSV file")
    
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution: {df['booking_complete'].value_counts().to_dict()}")
    
    return df


def preprocess_data(df):
    """Preprocess and encode data"""
    print("\n" + "="*80)
    print("PREPROCESSING DATA")
    print("="*80)
    
    data = df.copy()
    
    # Encode categorical variables
    categorical_cols = ['sales_channel', 'trip_type', 'flight_day', 'route', 'booking_origin']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le
    
    # Separate features and target
    X = data.drop('booking_complete', axis=1)
    y = data['booking_complete']
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    return X, y, label_encoders


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into train and test sets"""
    print("\n" + "="*80)
    print("SPLITTING DATA")
    print("="*80)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Train class distribution: {y_train.value_counts().to_dict()}")
    print(f"Test class distribution: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


def balance_classes_with_smote(X_train, y_train):
    """Apply SMOTE to balance classes"""
    print("\n" + "="*80)
    print("APPLYING SMOTE FOR CLASS BALANCING")
    print("="*80)
    
    print("Before SMOTE:")
    print(y_train.value_counts())
    
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print("\nAfter SMOTE:")
    print(pd.Series(y_train_balanced).value_counts())
    print(f"New training set shape: {X_train_balanced.shape}")
    
    return X_train_balanced, y_train_balanced


def tune_xgboost(X_train, y_train):
    """Hyperparameter tuning using GridSearchCV"""
    print("\n" + "="*80)
    print("HYPERPARAMETER TUNING WITH GRIDSEARCHCV")
    print("="*80)
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'scale_pos_weight': [1, 2, 3],
        'reg_alpha': [0, 0.1, 1],
        'reg_lambda': [1, 1.5, 2]
    }
    
    # Create base model
    base_model = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False,
        n_jobs=-1
    )
    
    # Use StratifiedKFold for cross-validation
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Perform GridSearch with ROC-AUC as scoring metric
    print("\nStarting GridSearchCV (this may take several minutes)...")
    print("Searching over", len(param_grid['n_estimators']) * len(param_grid['max_depth']) * 
          len(param_grid['learning_rate']) * len(param_grid['subsample']) * 
          len(param_grid['colsample_bytree']) * len(param_grid['scale_pos_weight']) * 
          len(param_grid['reg_alpha']) * len(param_grid['reg_lambda']), "combinations...")
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1,
        refit=True
    )
    
    grid_search.fit(X_train, y_train)
    
    print("\n" + "="*80)
    print("BEST PARAMETERS FOUND")
    print("="*80)
    print(grid_search.best_params_)
    print(f"\nBest CV Score (ROC-AUC): {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_


def evaluate_model(model, X, y, split_name=''):
    """Evaluate model performance"""
    print(f"\n{'='*80}")
    print(f"EVALUATION ON {split_name.upper()} SET")
    print("="*80)
    
    # Make predictions
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    
    # Display results
    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    print("\nConfusion Matrix:")
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=['Not Completed', 'Completed']))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist()
    }


def display_feature_importance(model, X_train):
    """Display feature importance"""
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE")
    print("="*80)
    
    importances = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 15 Most Important Features:")
    print(feature_importance.head(15).to_string(index=False))
    
    return feature_importance


def save_model(model, filename='best_xgboost_model.pkl'):
    """Save the trained model"""
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {filename}")


def save_metrics_and_predictions(model, X_train, y_train, X_test, y_test, 
                                  X_train_raw, X_test_raw, y_train_raw, y_test_raw):
    """Save metrics and predictions"""
    print("\n" + "="*80)
    print("SAVING PREDICTIONS AND METRICS")
    print("="*80)
    
    # Make predictions
    y_pred_train = model.predict(X_train_raw)
    y_proba_train = model.predict_proba(X_train_raw)[:, 1]
    y_pred_test = model.predict(X_test_raw)
    y_proba_test = model.predict_proba(X_test_raw)[:, 1]
    
    # Create predictions DataFrame
    predictions_data = []
    
    # Add training predictions
    for i in range(len(y_pred_train)):
        predictions_data.append({
            'model': 'XGBoost_Tuned',
            'split': 'train',
            'source': 'train',
            'prediction': int(y_pred_train[i]),
            'probability': float(y_proba_train[i]),
            'record_id': i
        })
    
    # Add test predictions
    for i in range(len(y_pred_test)):
        predictions_data.append({
            'model': 'XGBoost_Tuned',
            'split': 'test',
            'source': 'test',
            'prediction': int(y_pred_test[i]),
            'probability': float(y_proba_test[i]),
            'record_id': i
        })
    
    predictions_df = pd.DataFrame(predictions_data)
    predictions_df.to_csv('predictions_tuned_xgboost.csv', index=False)
    print("Predictions saved to predictions_tuned_xgboost.csv")
    
    # Calculate and save metrics
    train_metrics = evaluate_model(model, X_train_raw, y_train_raw, 'TRAIN')
    test_metrics = evaluate_model(model, X_test_raw, y_test_raw, 'TEST')
    
    metrics_summary = {
        'timestamp': datetime.now().isoformat(),
        'model': 'XGBoost_Tuned',
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'best_params': model.get_params()
    }
    
    with open('model_metrics_tuned.json', 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    
    print("Metrics saved to model_metrics_tuned.json")
    
    return train_metrics, test_metrics


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("XGBOOST HYPERPARAMETER TUNING")
    print("AirPriceTech Booking Conversion Prediction")
    print("="*80)
    
    # Load data
    df = load_data('customer_booking.csv')
    
    # Preprocess
    X, y, label_encoders = preprocess_data(df)
    
    # Split data
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = split_data(X, y)
    
    # Balance classes with SMOTE
    X_train_balanced, y_train_balanced = balance_classes_with_smote(X_train_raw, y_train_raw)
    
    # Hyperparameter tuning
    best_model, best_params, best_cv_score = tune_xgboost(X_train_balanced, y_train_balanced)
    
    # Evaluate on original (unbalanced) training set
    print("\n" + "="*80)
    print("EVALUATING ON ORIGINAL TRAINING SET")
    print("="*80)
    train_metrics = evaluate_model(best_model, X_train_raw, y_train_raw, 'TRAIN')
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("EVALUATING ON TEST SET")
    print("="*80)
    test_metrics = evaluate_model(best_model, X_test_raw, y_test_raw, 'TEST')
    
    # Feature importance
    feature_importance = display_feature_importance(best_model, X_train_raw)
    
    # Save model
    save_model(best_model, 'best_xgboost_model.pkl')
    
    # Save predictions and metrics
    save_metrics_and_predictions(
        best_model, X_train_balanced, y_train_balanced, 
        X_test_raw, y_test_raw, X_train_raw, X_test_raw, 
        y_train_raw, y_test_raw
    )
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"\nModel Performance:")
    print(f"  Training ROC-AUC: {train_metrics['roc_auc']:.4f}")
    print(f"  Training Recall:  {train_metrics['recall']:.4f}")
    print(f"  Test ROC-AUC:     {test_metrics['roc_auc']:.4f}")
    print(f"  Test Recall:      {test_metrics['recall']:.4f}")
    
    print(f"\nGenerated Files:")
    print("  - best_xgboost_model.pkl")
    print("  - predictions_tuned_xgboost.csv")
    print("  - model_metrics_tuned.json")
    
    print(f"\nTo use the model:")
    print("  import pickle")
    print("  model = pickle.load(open('best_xgboost_model.pkl', 'rb'))")
    print("  predictions = model.predict(X_new)")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

