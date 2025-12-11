import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os

# --- Configuration ---
HISTORY_FILE = 'results/training_history.json'
RESULTS_DIR = 'results'

# --- Main Execution ---
if __name__ == "__main__":
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load the history dictionary
    try:
        with open(HISTORY_FILE, 'r') as f:
            history = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: History file not found at {HISTORY_FILE}. Please ensure you ran model_training.py.")
        exit()
        
    epochs = range(1, len(history['loss']) + 1)
    
    # --- Plot 1: Loss vs. Epochs ---
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['loss'], 'b', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r', label='Validation Loss')
    plt.title('1. Model Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Binary Cross-Entropy)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, 'loss_history_plot.png'))
    plt.close()
    print("Plot 1: Loss History saved to results/loss_history_plot.png")

    
    # --- Plot 2: F1 Score vs. Epochs ---
    # The F1 metric was named 'f1_score_metric' in the training script
    f1_metric_name = 'f1_score_metric'
    val_f1_metric_name = 'val_f1_score_metric'
    
    if f1_metric_name in history and val_f1_metric_name in history:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history[f1_metric_name], 'b', label='Training F1 Score')
        plt.plot(epochs, history[val_f1_metric_name], 'r', label='Validation F1 Score')
        plt.title('2. Model F1 Score Over Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('F1 Score')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, 'f1_score_history_plot.png'))
        plt.close()
        print("Plot 2: F1 Score History saved to results/f1_score_history_plot.png")
    else:
        print("[Warning] F1 Score metric not found in history. Skipping F1 plot.")
        
    # --- Plot 3: Precision & Recall vs. Epochs (NEW PLOT) ---
    precision_metric_name = 'precision'
    recall_metric_name = 'recall'
    val_precision_metric_name = 'val_precision'
    val_recall_metric_name = 'val_recall'
    
    if precision_metric_name in history and recall_metric_name in history:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history[precision_metric_name], 'b', label='Training Precision')
        plt.plot(epochs, history[recall_metric_name], 'g', label='Training Recall')
        plt.plot(epochs, history[val_precision_metric_name], 'r--', label='Validation Precision')
        plt.plot(epochs, history[val_recall_metric_name], 'm--', label='Validation Recall')
        
        plt.title('3. Precision and Recall Over Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, 'precision_recall_history_plot.png'))
        plt.close()
        print("Plot 3: Precision & Recall History saved to results/precision_recall_history_plot.png")
    else:
        print("[Warning] Precision/Recall metrics not found in history. Skipping plot.")
        
    print("\nVisualization complete. Check the 'results/' folder for your charts.")