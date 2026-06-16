import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# --- 1. Data Loading and Preprocessing ---
def load_and_preprocess_data(file_path):
    """Loads the CSV file, converts data types, and engineers time-based features."""
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None
    
    # Convert 'Date' column to datetime objects
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Feature Engineering for Time Series
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['day'] = df['Date'].dt.day
    df['dayofweek'] = df['Date'].dt.dayofweek
    df['dayofyear'] = df['Date'].dt.dayofyear
    df['weekofyear'] = df['Date'].dt.isocalendar().week.astype(int)
    
    # Lag Features (Sales from 7 and 30 days prior)
    # Group by Product and Country to ensure lags are calculated correctly per time series
    df = df.sort_values(by=['Country', 'Product', 'Date']).reset_index(drop=True)
    
    df['sales_lag_7'] = df.groupby(['Country', 'Product'])['Sales'].shift(7)
    df['sales_lag_30'] = df.groupby(['Country', 'Product'])['Sales'].shift(30)

    # Fill NaN values created by lagging (using 0 or mean is common; we use 0 here for simplicity)
    df = df.fillna(0) 

    # --- 2. Encoding Categorical Variables ---
    # Label Encoding for Country and Product
    
    # Store encoders to transform input data later
    label_encoders = {}
    
    for col in ['Country', 'Product']:
        le = LabelEncoder()
        df[col + '_encoded'] = le.fit_transform(df[col])
        label_encoders[col] = le
        
    return df, label_encoders

# --- 3. Model Training ---
def train_model(df):
    """Trains a LightGBM model for demand forecasting."""
    
    # Define features and target
    features = [
        'year', 'month', 'day', 'dayofweek', 'dayofyear', 'weekofyear',
        'sales_lag_7', 'sales_lag_30', 
        'Country_encoded', 'Product_encoded'
    ]
    target = 'Sales'
    
    # Split data into training and validation sets (using a time-based split is crucial)
    # We use the last year (2025) as the validation set
    train_data = df[df['year'] < 2025]
    valid_data = df[df['year'] == 2025]
    
    X_train, y_train = train_data[features], train_data[target]
    X_valid, y_valid = valid_data[features], valid_data[target]
    
    # Initialize LightGBM model
    # LightGBM is chosen for its speed and performance on structured data
    lgb_params = {
        'objective': 'regression_l1', # Mean Absolute Error objective is robust
        'metric': 'mae',
        'n_estimators': 1000,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'verbose': -1,
        'n_jobs': -1,
        'seed': 42
    }
    
    model = lgb.LGBMRegressor(**lgb_params)
    
    # Train the model with early stopping
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    # FIX: Changed 'mae' to 'l1' for correct key lookup in LightGBM's best_score_ dictionary
    print(f"\nModel Training Complete. Best MAE on Validation Set: {model.best_score_['valid_0']['l1']:.2f}")
    
    return model

# --- 4. Main Execution and Saving ---
if __name__ == "__main__":
    DATA_FILE = "demand_forecasting_data_full.csv"
    MODEL_FILE = "lgbm_demand_forecaster.pkl"
    ENCODERS_FILE = "label_encoders.pkl"
    
    print(f"Starting model training process for {DATA_FILE}...")
    
    df, encoders = load_and_preprocess_data(DATA_FILE)
    
    if df is not None:
        model = train_model(df)
        
        # Save the trained model
        with open(MODEL_FILE, 'wb') as f:
            pickle.dump(model, f)
        print(f"Trained model successfully saved as {MODEL_FILE}")
        
        # Save the label encoders
        with open(ENCODERS_FILE, 'wb') as f:
            pickle.dump(encoders, f)
        print(f"Label encoders successfully saved as {ENCODERS_FILE}")
        
        # Save the historical sales data for lag feature generation during prediction
        df_history = df[['Date', 'Country', 'Product', 'Sales']].tail(100) # Keep recent history for lag features
        df_history.to_csv("historical_sales_for_lags.csv", index=False)
        print("Recent historical sales data saved for prediction script use.")
