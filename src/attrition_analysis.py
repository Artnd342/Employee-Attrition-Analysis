import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

# Ensure directories exist
os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)

def load_and_preprocess_data(filepath):
    """Loads employee data, handles preprocessing, and splits for classification."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please ensure 'employee_data.csv' is in the 'data/' folder.")
    
    df = pd.read_csv(filepath)
    
    X = df.drop(columns=['Attrition'])
    y = df['Attrition']
    
    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns

def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """Trains a classification model and builds HR dashboard visuals."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("--- Employee Attrition Classification Metrics ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Generate HR Dashboard KPI matrix visual
    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Purples')
    plt.title('HR Dashboard: Attrition Prediction Matrix')
    plt.xlabel('Predicted Turnover (0: Retained, 1: Resigned)')
    plt.ylabel('Actual Status')
    plt.tight_layout()
    plt.savefig('outputs/attrition_dashboard_metrics.png')
    plt.close()
    print("\nHR dashboard chart successfully saved to 'outputs/' directory.")

if __name__ == "__main__":
    dataset_path = "data/employee_data.csv"
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(dataset_path)
    train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)