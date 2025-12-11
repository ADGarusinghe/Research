import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# --- Global Configuration ---
RANDOM_SEED = 42
TARGET_COLUMN = 'fake'
FILTERED_DATA_PATH = 'data/processed'
RESULTS_DIR = 'results'
TIME_STEPS = 1
THRESHOLD = 0.5

# List of all four model configurations
MODEL_CONFIGS = [
    {
        'name': 'Boruta + BiLSTM',
        'data_file': 'boruta_filtered_data.csv',
        'model_file': 'bilstm_b.h5',
        'history_file': 'history_bilstm_b.json'
    },
    {
        'name': 'Boruta + LSTM',
        'data_file': 'boruta_filtered_data.csv',
        'model_file': 'lstm_b.h5',
        'history_file': 'history_lstm_b.json'
    },
    {
        'name': 'RoboBoruta + BiLSTM',
        'data_file': 'roboruta_filtered_data.csv',
        'model_file': 'bilstm_rb.h5',
        'history_file': 'history_bilstm_rb.json'
    },
    {
        'name': 'RoboBoruta + LSTM',
        'data_file': 'roboruta_filtered_data.csv',
        'model_file': 'lstm_rb.h5',
        'history_file': 'history_lstm_rb.json'
    }
]

# --- Function to Plot Training History ---
def plot_history_for_model(config):
    history_path = os.path.join(RESULTS_DIR, config['history_file'])
    
    try:
        with open(history_path, 'r') as f:
            history = json.load(f)
    except FileNotFoundError:
        return # Skip if file doesn't exist
        
    epochs = range(1, len(history['loss']) + 1)
    model_name = config['name']
    
    # Check for the actual metric keys saved (handles case inconsistencies)
    P_key = next((k for k in history if k.lower() == 'precision'), None)
    R_key = next((k for k in history if k.lower() == 'recall'), None)
    F1_key = next((k for k in history if 'f1_score_metric' in k), None)
    Val_P_key = next((k for k in history if k.lower() == 'val_precision'), None)
    Val_R_key = next((k for k in history if k.lower() == 'val_recall'), None)
    Val_F1_key = next((k for k in history if 'val_f1_score_metric' in k), None)

    
    # 1. Plot Loss History
    plt.figure(figsize=(12, 5))
    plt.plot(epochs, history['loss'], 'b', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r', label='Validation Loss')
    plt.title(f'Loss History: {model_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, f"loss_history_{config['model_file'][:-3]}.png"))
    plt.close()

    # 2. Plot F1 and P/R History
    if F1_key and P_key:
        plt.figure(figsize=(12, 5))
        
        # F1 Score
        plt.plot(epochs, history[F1_key], 'b', label='Train F1 Score')
        plt.plot(epochs, history[Val_F1_key], 'r', label='Validation F1 Score')
        
        # Precision and Recall
        plt.plot(epochs, history[P_key], 'g--', label='Train Precision')
        plt.plot(epochs, history[R_key], 'c:', label='Train Recall')
        plt.plot(epochs, history[Val_P_key], 'm--', label='Validation Precision')
        plt.plot(epochs, history[Val_R_key], 'y:', label='Validation Recall')

        plt.title(f'Metrics History (F1, P, R): {model_name}')
        plt.xlabel('Epochs')
        plt.ylabel('Score')
        plt.legend(loc='lower left', fontsize='small')
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, f"f1_metrics_history_{config['model_file'][:-3]}.png"))
        plt.close()

    print(f"✅ Generated history plots for {model_name}")


# --- Function to Plot Confusion Matrix ---
def plot_confusion_matrix_for_model(config):
    model_path = os.path.join(RESULTS_DIR, config['model_file'])
    data_path = os.path.join(FILTERED_DATA_PATH, config['data_file'])
    
    try:
        model = load_model(model_path) 
        filtered_data = pd.read_csv(data_path)
    except FileNotFoundError:
        return # Skip if file doesn't exist

    # Prepare Data
    X = filtered_data.drop(TARGET_COLUMN, axis=1).values
    y = filtered_data[TARGET_COLUMN].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_reshaped = X_scaled.reshape(X_scaled.shape[0], TIME_STEPS, X_scaled.shape[1])
    
    # Use the same split as the training script
    X_train, X_test, y_train, y_test = train_test_split(
        X_reshaped, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    
    # Get predictions
    y_prob = model.predict(X_test, verbose=0)
    y_pred = (y_prob >= THRESHOLD).astype(int)
    
    # Generate and Plot Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(7, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real (0)', 'Fake (1)'])
    
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title(f"Confusion Matrix: {config['name']}")
    
    plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{config['model_file'][:-3]}.png"))
    plt.close()
    
    print(f"✅ Generated confusion matrix for {config['name']}")


# --- Main Execution ---
if __name__ == "__main__":
    print("--- Starting Plot Generation for 4 Models ---")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    for config in MODEL_CONFIGS:
        print(f"\n--- Processing {config['name']} ---")
        plot_history_for_model(config)
        plot_confusion_matrix_for_model(config)
        
    print("\nDocumentation generation complete. Check the 'results/' folder for your plots.")