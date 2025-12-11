import pandas as pd
import numpy as np
import os
import joblib 
import json # ADDED: Required for saving training history
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras import backend as K 

# --- ADD THESE LINES AT THE VERY TOP OF THE SCRIPT ---
import tensorflow as tf

# 1. Disable TF internal parallelism and non-deterministic optimizations
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # Disables the optimization warned about in your terminal

# --- Configuration ---
RANDOM_SEED = 42
TARGET_COLUMN = 'fake'  
INPUT_FILE = 'data/processed/boruta_filtered_data.csv' 
OUTPUT_MODEL_FILE = 'results/model_lstm.h5' 
SCALER_OUTPUT_FILE = 'results/scaler.joblib'
HISTORY_OUTPUT_FILE = 'results/training_history_lstm.json'
CUSTOM_LEARNING_RATE = 0.0005 

# Set a random seed for reproducibility
np.random.seed(RANDOM_SEED)
import tensorflow as tf
tf.random.set_seed(RANDOM_SEED)


# --- Custom F1 Score Metric ---
def f1_score_metric(y_true, y_pred):
    # CRITICAL FIX: Cast y_true to float32 to match y_pred data type
    y_true_float = K.cast(y_true, 'float32') 
    
    true_positives = K.sum(K.round(K.clip(y_true_float * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true_float, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())
    
    f1 = 2 * (precision * recall) / (precision + recall + K.epsilon())
    return f1

# --- Step 1: Load and Prepare Filtered Data ---
print(f"Loading filtered data from: {INPUT_FILE}")
try:
    filtered_data = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print(f"Error: Filtered data not found at {INPUT_FILE}. Please ensure you ran feature_selection.py successfully.")
    exit()

X = filtered_data.drop(TARGET_COLUMN, axis=1).values
y = filtered_data[TARGET_COLUMN].values

N_FEATURES = X.shape[1] 

# 1. Scaling: Normalize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save the scaler object for later use in prediction!
joblib.dump(scaler, SCALER_OUTPUT_FILE)
print(f"StandardScaler saved to {SCALER_OUTPUT_FILE}")

# 2. Reshaping for BiLSTM: (samples, time steps, features)
TIME_STEPS = 1
X_reshaped = X_scaled.reshape(X_scaled.shape[0], TIME_STEPS, N_FEATURES)

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X_reshaped, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

# --- Step 2: Stacked BiLSTM Model Definition (Optimized) ---
print("\nDefining Stacked BiLSTM Model Architecture...")

model = Sequential([
    # First BiLSTM Layer: Must return sequences
    Bidirectional(
        LSTM(units=64, return_sequences=True),
        input_shape=(TIME_STEPS, N_FEATURES)
    ),
    
    Dropout(0.5),
    
    # Second BiLSTM Layer: Final layer does NOT return sequences
    Bidirectional(
        LSTM(units=32, return_sequences=False)
    ), 
    
    Dropout(0.5),
    
    # Final Dense Layer for binary classification
    Dense(1, activation='sigmoid') 
])

# Use custom Adam optimizer with a lower learning rate
custom_optimizer = Adam(learning_rate=CUSTOM_LEARNING_RATE)

# Compile Model
model.compile(
    optimizer=custom_optimizer, 
    loss='binary_crossentropy', 
    metrics=['accuracy', 'Precision', 'Recall', f1_score_metric] 
)

# --- Step 3: Train the Model ---
print("\nStarting Stacked BiLSTM Model Training...")

# Create 'results' directory if it doesn't exist
os.makedirs(os.path.dirname(OUTPUT_MODEL_FILE), exist_ok=True)

# Callbacks to stop training if validation performance stops improving
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint(OUTPUT_MODEL_FILE, save_best_only=True, monitor='val_loss')
]

history = model.fit(
    X_train, y_train, 
    epochs=50, 
    batch_size=32, 
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)

# --- History Saving Block (Enables Plotting) ---
history_dict = history.history
# FIX: Convert all NumPy arrays to standard Python lists for JSON serialization
history_dict = {key: [float(val) for val in value] for key, value in history_dict.items()} 

try:
    with open(HISTORY_OUTPUT_FILE, 'w') as f:
        json.dump(history_dict, f)
    print(f"Training history successfully saved to: {HISTORY_OUTPUT_FILE}")
except Exception as e:
    print(f"ERROR: Failed to save history for plotting. Details: {e}")
    
# --- Step 4: Evaluate and Save (Final Formatting) ---
# Evaluate with standard metrics
loss, accuracy, precision, recall, f1_val = model.evaluate(X_test, y_test, verbose=0)

# Calculate F1 Score based on standard metrics for final report
f1_score_calc = 2 * (precision * recall) / (precision + recall + K.epsilon())

print("\n--- Stacked BiLSTM Model Evaluation Results ---")
print(f"Loss: {loss:.4f}")
# Updated to show metrics as clear percentages
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision (Minimize False Positives): {precision * 100:.2f}%")
print(f"Recall (Minimize Missed Fakes): {recall * 100:.2f}%")
print(f"F1 Score (Balanced Metric): {f1_score_calc * 100:.2f}% (Calculated)")
print(f"\nBest model saved to: {OUTPUT_MODEL_FILE}")