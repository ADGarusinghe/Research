import pandas as pd
import numpy as np
import os
import joblib 
import json 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras import backend as K 

# --- Configuration: RoboBoruta + BiLSTM ---
RANDOM_SEED = 42
TARGET_COLUMN = 'fake'
INPUT_FILE = 'data/processed/roboruta_filtered_data.csv' # <<< ROBORUTA INPUT
OUTPUT_MODEL_FILE = 'results/bilstm_rb.h5' # Unique model filename
SCALER_OUTPUT_FILE = 'results/scaler.joblib' # (Uses same scaler file)
HISTORY_OUTPUT_FILE = 'results/history_bilstm_rb.json' # Unique history filename
CUSTOM_LEARNING_RATE = 0.0005 

# Enforce Determinism (for reproducibility)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
np.random.seed(RANDOM_SEED)
import tensorflow as tf
tf.random.set_seed(RANDOM_SEED)


# --- Custom F1 Score Metric ---
def f1_score_metric(y_true, y_pred):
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
    print(f"Error: Filtered data not found at {INPUT_FILE}.")
    exit()

X = filtered_data.drop(TARGET_COLUMN, axis=1).values
y = filtered_data[TARGET_COLUMN].values

N_FEATURES = X.shape[1] 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_OUTPUT_FILE)
print(f"StandardScaler saved to {SCALER_OUTPUT_FILE}")

TIME_STEPS = 1
X_reshaped = X_scaled.reshape(X_scaled.shape[0], TIME_STEPS, N_FEATURES)

X_train, X_test, y_train, y_test = train_test_split(
    X_reshaped, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

# --- Step 2: Stacked BiLSTM Model Definition ---
print("\nDefining Stacked BiLSTM Model Architecture...")

model = Sequential([
    # First BiLSTM Layer (Bi-directional)
    Bidirectional(
        LSTM(units=64, return_sequences=True),
        input_shape=(TIME_STEPS, N_FEATURES)
    ),
    
    Dropout(0.5),
    
    # Second BiLSTM Layer (Bi-directional)
    Bidirectional(
        LSTM(units=32, return_sequences=False)
    ), 
    
    Dropout(0.5),
    
    # Final Dense Layer
    Dense(1, activation='sigmoid') 
])

custom_optimizer = Adam(learning_rate=CUSTOM_LEARNING_RATE)
model.compile(
    optimizer=custom_optimizer, 
    loss='binary_crossentropy', 
    metrics=['accuracy', 'Precision', 'Recall', f1_score_metric] 
)

# --- Step 3 & 4: Train, Evaluate, and Save ---
print("\nStarting BiLSTM Model Training (RoboBoruta Features)...")
os.makedirs(os.path.dirname(OUTPUT_MODEL_FILE), exist_ok=True)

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

# History Saving Block
history_dict = history.history
history_dict = {key: [float(val) for val in value] for key, value in history_dict.items()} 

try:
    with open(HISTORY_OUTPUT_FILE, 'w') as f:
        json.dump(history_dict, f)
    print(f"Training history successfully saved to: {HISTORY_OUTPUT_FILE}")
except Exception as e:
    print(f"ERROR: Failed to save history for plotting. Details: {e}")
    
# Final Evaluation (for printout)
loss, accuracy, precision, recall, f1_val = model.evaluate(X_test, y_test, verbose=0)
f1_score_calc = 2 * (precision * recall) / (precision + recall + K.epsilon())

print("\n--- Model 4 (RoboBoruta + BiLSTM) Results ---")
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"F1 Score (Balanced Metric): {f1_score_calc * 100:.2f}% (Calculated)")
print(f"\nModel saved to: {OUTPUT_MODEL_FILE}")