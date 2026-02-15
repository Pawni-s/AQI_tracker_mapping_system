"""
Air Quality Prediction - ML Model Comparison
Crowdsourced Air Pollution Tracker
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                            confusion_matrix, classification_report, roc_curve, 
                            auc, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)

print("AIR QUALITY PREDICTION - COMPREHENSIVE ML ANALYSIS")
print("\nLOADING DATASET")
try:
    df = pd.read_csv('AirQualityUCI.csv', sep=';', decimal=',')
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    print(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
except FileNotFoundError:
    print("Creating sample dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    temperature = np.random.uniform(5, 35, n_samples)
    humidity = np.random.uniform(20, 90, n_samples)
    co = np.random.uniform(0.5, 4.0, n_samples) + temperature * 0.05
    no2 = np.random.uniform(10, 180, n_samples) - humidity * 0.3
    o3 = np.random.uniform(5, 140, n_samples) + temperature * 1.2
    pm10 = np.random.uniform(10, 90, n_samples) - humidity * 0.2
    aqi = (co * 20 + no2 * 0.8 + o3 * 0.6 + pm10 * 1.5 + 
           np.random.normal(0, 10, n_samples))
    
    df = pd.DataFrame({
        'CO': co, 'NO2': no2, 'O3': o3, 'PM10': pm10,
        'Temperature': temperature, 'Humidity': humidity, 'AQI': aqi
    })
    
    for col in df.columns:
        mask = np.random.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan
    
    print(f"Sample dataset created: {df.shape[0]} rows × {df.shape[1]} columns")

print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")

print("\nCLEANING MISSING VALUES")


missing_info = pd.DataFrame({
    'Column': df.columns,
    'Missing': df.isnull().sum().values,
    'Percentage': (df.isnull().sum().values / len(df) * 100).round(2)
})
print(f"\n{missing_info}")

original_size = len(df)
df_clean = df.dropna()

print(f"\nRows before: {original_size}")
print(f"Rows after: {len(df_clean)}")
print(f"Data retained: {(len(df_clean)/original_size*100):.2f}%")

if 'AQI' in df_clean.columns:
    target_col = 'AQI'
else:
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    target_col = numeric_cols[-1]

feature_cols = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                if col != target_col]

X = df_clean[feature_cols]
y_regression = df_clean[target_col]

def categorize_aqi(aqi_value):
    if aqi_value <= 50:
        return 0  
    elif aqi_value <= 100:
        return 1  
    elif aqi_value <= 150:
        return 2  
    elif aqi_value <= 200:
        return 3 
    else:
        return 4  
y_classification = y_regression.apply(categorize_aqi)

print(f"\nFeatures: {feature_cols}")
print(f"Target (Regression): {target_col}")
print(f"Target (Classification): AQI Category")
print(f"X shape: {X.shape}, y shape: {y_regression.shape}")

print(f"\nAQI Category Distribution:")
category_names = ['Good', 'Moderate', 'Unhealthy', 'Very Unhealthy', 'Hazardous']
for i, name in enumerate(category_names):
    count = (y_classification == i).sum()
    print(f"  {name}: {count} ({count/len(y_classification)*100:.1f}%)")

print("\nTRAIN-TEST SPLIT")


X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_regression, test_size=0.2, random_state=42)

_, _, y_clf_train, y_clf_test = train_test_split(
    X, y_classification, test_size=0.2, random_state=42)

print(f"Training set: {len(X_train)} samples (80%)")
print(f"Testing set: {len(X_test)} samples (20%)")

print("TRAINING REGRESSION MODELS")

regression_models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
}

regression_results = {}

print("\nTraining regression models...")
for name, model in regression_models.items():
    print(f"→ {name}...", end=" ")
    model.fit(X_train, y_reg_train)
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_rmse = np.sqrt(mean_squared_error(y_reg_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_reg_test, y_test_pred))
    train_mae = mean_absolute_error(y_reg_train, y_train_pred)
    test_mae = mean_absolute_error(y_reg_test, y_test_pred)
    train_r2 = r2_score(y_reg_train, y_train_pred)
    test_r2 = r2_score(y_reg_test, y_test_pred)
    
    regression_results[name] = {
        'model': model,
        'train_rmse': train_rmse, 'test_rmse': test_rmse,
        'train_mae': train_mae, 'test_mae': test_mae,
        'train_r2': train_r2, 'test_r2': test_r2,
        'predictions': y_test_pred
    }
  
print("\nREGRESSION MODEL COMPARISON")

reg_comparison = []
for name, metrics in regression_results.items():
    reg_comparison.append({
        'Model': name,
        'RMSE': metrics['test_rmse'],
        'MAE': metrics['test_mae'],
        'R² Score': metrics['test_r2']
    })

reg_df = pd.DataFrame(reg_comparison).sort_values('R² Score', ascending=False)
print(f"\n{reg_df.to_string(index=False)}")

best_reg_model = reg_df.iloc[0]['Model']
print(f"\nBest Regression Model: {best_reg_model}")
print(f"  RMSE: {reg_df.iloc[0]['RMSE']:.4f}")
print(f"  MAE: {reg_df.iloc[0]['MAE']:.4f}")
print(f"  R²: {reg_df.iloc[0]['R² Score']:.4f}")

print("TRAINING CLASSIFICATION MODELS")

classification_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree Classifier': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest Classifier': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
}

classification_results = {}

print("\nTraining classification models...")
for name, model in classification_models.items():
    print(f"→ {name}...", end=" ")
    model.fit(X_train, y_clf_train)
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_accuracy = (y_train_pred == y_clf_train).mean()
    test_accuracy = (y_test_pred == y_clf_test).mean()
    
    classification_results[name] = {
        'model': model,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'predictions': y_test_pred,
        'y_test': y_clf_test
    }
   
print("\nCLASSIFICATION MODEL COMPARISON")
clf_comparison = []
for name, metrics in classification_results.items():
    clf_comparison.append({
        'Model': name,
        'Train Accuracy': metrics['train_accuracy'],
        'Test Accuracy': metrics['test_accuracy']
    })

clf_df = pd.DataFrame(clf_comparison).sort_values('Test Accuracy', ascending=False)
print(f"\n{clf_df.to_string(index=False)}")

best_clf_model = clf_df.iloc[0]['Model']
print(f"\nBest Classification Model: {best_clf_model}")
print(f"  Test Accuracy: {clf_df.iloc[0]['Test Accuracy']:.4f}")

print("DETAILED CLASSIFICATION METRICS ")

best_clf_predictions = classification_results[best_clf_model]['predictions']
best_clf_y_test = classification_results[best_clf_model]['y_test']

print(f"\nConfusion Matrix for {best_clf_model}:")
cm = confusion_matrix(best_clf_y_test, best_clf_predictions)
print(cm)

print("\nPer-Class Metrics:")
unique_classes = sorted(np.unique(y_classification))
for i in unique_classes:
    if i < cm.shape[0]:
        category = category_names[i]
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\n{category}:")
        print(f"  True Positives: {tp}")
        print(f"  False Positives: {fp}")
        print(f"  False Negatives: {fn}")
        print(f"  True Negatives: {tn}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")

print("Classification Report:")

unique_classes = sorted(np.unique(y_classification))
target_names_used = [category_names[i] for i in unique_classes]
print(classification_report(best_clf_y_test, best_clf_predictions, 
                           labels=unique_classes,
                           target_names=target_names_used, zero_division=0))
