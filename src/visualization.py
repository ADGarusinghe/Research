import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import os

# --- Configuration ---
RAW_FILE = 'data/raw/raw_data.xlsx' 
BORUTA_FILTERED_FILE = 'data/processed/boruta_filtered_data.csv' # RENAMED variable
ROBORUTA_FILTERED_FILE = 'data/processed/roboruta_filtered_data.csv' # NEW variable
TARGET_COLUMN = 'fake'
RANDOM_SEED = 42
RESULTS_DIR = 'results'

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Function to Prepare Data (Used for Feature Importance) ---
def prepare_data(df, target_col):
    X = df.drop(target_col, axis=1).copy()
    y = df[target_col].values
    
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.dropna(axis=1, how='all').fillna(0)
    
    # Scaling is needed for accurate RF importance comparison
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    
    return X_scaled, y, X.columns.tolist()

# --- Chart 1: Class Distribution (Unchanged) ---
def plot_class_distribution(raw_data):
    """Plots the distribution of the target variable (Fake vs. Real)."""
    plt.figure(figsize=(6, 5))
    counts = raw_data[TARGET_COLUMN].value_counts()
    total = counts.sum()
    
    counts.plot(kind='bar', color=['#1f77b4', '#ff7f0e'])
    plt.title('Class Distribution (Real vs. Fake Profiles)')
    plt.xlabel('Profile Type')
    plt.ylabel('Count')
    plt.xticks(ticks=[0, 1], labels=['Real', 'Fake'], rotation=0)
    
    # Add counts and percentage labels
    for i, count in enumerate(counts):
        plt.text(i, count + (total*0.01), f"{count}\n({count/total*100:.1f}%)", 
                 ha='center', va='bottom', fontsize=10)
        
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'class_distribution.png'))
    plt.close()
    print("✅ Generated: Class distribution saved to results/class_distribution.png")

# --- Chart 2: Feature Importance (Generalized) ---
def plot_feature_importance(X_filtered, y, feature_names, title_suffix, filename_prefix):
    """Calculates and plots feature importance using Random Forest."""
    rf_model = RandomForestClassifier(n_estimators=500, n_jobs=-1, 
                                      class_weight='balanced', max_depth=10, 
                                      random_state=RANDOM_SEED)
    rf_model.fit(X_filtered, y)
    
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=True)
    
    plt.figure(figsize=(10, 7))
    importances.plot(kind='barh', color='skyblue')
    plt.title(f'Feature Importance ({title_suffix})') # Use dynamic title
    plt.xlabel('Importance Score (Mean Decrease in Impurity)')
    plt.ylabel('Feature')
    plt.tight_layout()
    # Use dynamic filename prefix
    plt.savefig(os.path.join(RESULTS_DIR, f"{filename_prefix}_feature_importance.png")) 
    plt.close()
    print(f"✅ Generated: Feature importance saved to results/{filename_prefix}_feature_importance.png")


# --- Main Execution ---
if __name__ == "__main__":
    
    # --- 1. Class Distribution Plot ---
    try:
        raw_data = pd.read_excel(RAW_FILE)
        plot_class_distribution(raw_data)
    except FileNotFoundError:
        print(f"[Warning] Raw file not found at {RAW_FILE}. Skipping Class Distribution chart.")
        
    # --- 2. Feature Importance Plots (LOOP) ---
    
    # Define files to process
    feature_files = [
        (BORUTA_FILTERED_FILE, "Boruta Selected", "boruta"),
        (ROBORUTA_FILTERED_FILE, "RoboBoruta Selected", "roboruta")
    ]
    
    for file_path, title_suffix, filename_prefix in feature_files:
        try:
            filtered_data = pd.read_csv(file_path)
            X_filtered, y_filtered, feature_names = prepare_data(filtered_data, TARGET_COLUMN)
            
            plot_feature_importance(
                X_filtered, 
                y_filtered, 
                feature_names, 
                title_suffix, 
                filename_prefix
            )
            
        except FileNotFoundError:
            print(f"[Warning] Filtered file not found at {file_path}. Run corresponding feature selection script first.")
        
    print("\nStatic visualization complete.")