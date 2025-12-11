import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# --- Configuration ---
RANDOM_SEED = 42
TARGET_COLUMN = 'fake'
MODEL_PATH = 'results/model_bilstm.h5'
FILTERED_FILE = 'data/processed/boruta_filtered_data.csv'
TIME_STEPS = 1
THRESHOLD = 0.5 # Classification threshold

# --- Main Execution ---
if __name__ == "__main__":
    print("Loading data and model to generate Confusion Matrix...")

    try:
        # Load filtered data
        filtered_data = pd.read_csv(FILTERED_FILE)
        X = filtered_data.drop(TARGET_COLUMN, axis=1).values
        y = filtered_data[TARGET_COLUMN].values
        
        # Scale data (need to retrain the scaler for the test split, or just use the whole dataset)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_reshaped = X_scaled.reshape(X_scaled.shape[0], TIME_STEPS, X_scaled.shape[1])
        
        # Use the same split as the training script to get the validation/test set
        X_train, X_test, y_train, y_test = train_test_split(
            X_reshaped, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
        )
        
        # Load the best trained model
        model = load_model(MODEL_PATH)
        
    except FileNotFoundError as e:
        print(f"ERROR: Missing file for Confusion Matrix. Ensure {MODEL_PATH} and {FILTERED_FILE} exist.")
        exit()
        
    # 1. Get predictions (probabilities)
    y_prob = model.predict(X_test, verbose=0)
    
    # 2. Convert probabilities to binary predictions using the threshold
    y_pred = (y_prob >= THRESHOLD).astype(int)
    
    # 3. Generate the Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # 4. Plot the Matrix
    plt.figure(figsize=(7, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real (0)', 'Fake (1)'])
    
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title('4. Confusion Matrix for Fake Profile Detection')
    
    plt.savefig(os.path.join('results', 'confusion_matrix_plot.png'))
    plt.close()
    
    print("Plot 4: Confusion Matrix saved to results/confusion_matrix_plot.png")
    print("\nAll necessary plots for your documentation are complete.")