import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from typing import List, Tuple, Optional

# --- Configuration ---
MODEL_PATH = 'results/model_bilstm.h5'
SCALER_PATH = 'results/scaler.joblib'

# The 10 CONFIRMED features from your Boruta step (MUST BE IN THIS EXACT ORDER)
FEATURE_ORDER = [
    'profile pic', 'nums/length username', 'fullname words', 'nums/length fullname', 
    'description length', 'external URL', 'private', '#posts', 
    '#followers', '#follows'
]
TIME_STEPS = 1
THRESHOLD = 0.5  # Standard classification threshold

def preprocess_input(raw_input_data: List[float], scaler, feature_order: List[str]) -> np.ndarray:
    """
    Takes raw feature list, scales it, and reshapes it for the BiLSTM model.
    """
    # 1. Convert to DataFrame (ensures correct feature order/names)
    input_df = pd.DataFrame([raw_input_data], columns=feature_order)
    
    # 2. Convert to numpy array
    input_np = input_df.values
    
    # 3. Scaling (MUST use the saved scaler)
    input_scaled = scaler.transform(input_np)
    
    # 4. Reshaping for BiLSTM (N_samples, TIME_STEPS, N_features)
    input_reshaped = input_scaled.reshape(input_scaled.shape[0], TIME_STEPS, input_scaled.shape[1])
    
    return input_reshaped

def predict_profile(input_data: List[float]) -> Tuple[Optional[str], Optional[float]]:
    """Loads model/scaler and makes a prediction."""
    try:
        # Load the artifacts
        model = load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        print(f"\n[ERROR] Could not load model/scaler. Ensure files are in the 'results/' folder.")
        print(f"Details: {e}")
        return None, None
    
    # Preprocess the data
    X_processed = preprocess_input(input_data, scaler, FEATURE_ORDER)
    
    # Make prediction
    probability = model.predict(X_processed, verbose=0)[0][0]
    
    # Classify based on threshold
    prediction = 'FAKE' if probability >= THRESHOLD else 'REAL'
    
    return prediction, float(probability)

def get_interactive_input() -> Optional[List[float]]:
    """Prompts the user to enter 10 feature values interactively."""
    print("\n" + "="*60)
    print(" INTERACTIVE PROFILE PREDICTION ")
    print("="*60)
    print("Please enter the 10 feature values for the profile you wish to test.")
    print("NOTE: Enter numbers only. Use 1/0 for boolean fields.")
    
    raw_inputs = []
    
    for i, feature in enumerate(FEATURE_ORDER):
        try:
            # Prompt for input, including the expected value range/type
            if feature in ['profile pic', 'external URL', 'private']:
                prompt = f"[{i+1}/10] {feature} (1=Yes, 0=No): "
            elif feature in ['fullname words']:
                prompt = f"[{i+1}/10] {feature} (Word Count): "
            elif feature in ['#posts', '#followers', '#follows']:
                prompt = f"[{i+1}/10] {feature} (Count): "
            else:
                prompt = f"[{i+1}/10] {feature}: "
                
            value = input(prompt)
            raw_inputs.append(float(value))
        except ValueError:
            print("\n[ERROR] Invalid input. Please enter a valid number.")
            return None
        
    print("="*60)
    return raw_inputs

if __name__ == "__main__":
    # Get interactive input from the user
    test_input_data = get_interactive_input()

    if test_input_data is not None:
        print("\n--- Running Prediction ---")
        
        # Run the prediction
        result, prob = predict_profile(test_input_data)
        
        if result:
            print("\n\n" + "*"*40)
            print(f"       PREDICTION: {result}      ")
            print(f"       CONFIDENCE: {prob:.4f}      ")
            print("*"*40)