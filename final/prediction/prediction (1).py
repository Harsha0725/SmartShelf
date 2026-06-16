import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import os

# --- Constants ---
MODEL_FILE = "lgbm_demand_forecaster.pkl"
ENCODERS_FILE = "label_encoders.pkl"
HISTORY_FILE = "historical_sales_for_lags.csv"

# --- 1. Helper Functions ---
def load_assets():
    """Loads the trained model and label encoders."""
    try:
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        with open(ENCODERS_FILE, 'rb') as f:
            encoders = pickle.load(f)
        history_df = pd.read_csv(HISTORY_FILE)
        history_df['Date'] = pd.to_datetime(history_df['Date'])
        return model, encoders, history_df
    except FileNotFoundError as e:
        print(f"Error: Required asset file not found. Please ensure '{e.filename}' exists.")
        print("Run 'demand_forecasting_model.py' first to generate model assets.")
        exit()

def prepare_prediction_data(forecast_date, country, encoders, history_df):
    """
    Creates a DataFrame of all products for the given date and country, 
    including required encoded and lag features.
    """
    # 1. Get all unique products from the encoder
    products = encoders['Product'].classes_
    
    # 2. Create the base prediction DataFrame
    pred_data = pd.DataFrame({
        'Date': [forecast_date] * len(products),
        'Country': [country] * len(products),
        'Product': products
    })
    pred_data['Date'] = pd.to_datetime(pred_data['Date'])
    
    # 3. Feature Engineering
    pred_data['year'] = pred_data['Date'].dt.year
    pred_data['month'] = pred_data['Date'].dt.month
    pred_data['day'] = pred_data['Date'].dt.day
    pred_data['dayofweek'] = pred_data['Date'].dt.dayofweek
    pred_data['dayofyear'] = pred_data['Date'].dt.dayofyear
    pred_data['weekofyear'] = pred_data['Date'].dt.isocalendar().week.astype(int)
    
    # 4. Encoding
    pred_data['Country_encoded'] = encoders['Country'].transform([country] * len(products))
    pred_data['Product_encoded'] = encoders['Product'].transform(products)
    
    # 5. Lag Features (Crucial: requires historical data)
    
    # Function to safely get a historical sales value
    def get_lag_sales(target_date, product, lag_days):
        lag_date = target_date - timedelta(days=lag_days)
        
        # Filter historical data for the specific date, country, and product
        lag_value = history_df[
            (history_df['Date'].dt.date == lag_date.date()) & 
            (history_df['Country'] == country) & 
            (history_df['Product'] == product)
        ]['Sales'].values
        
        return lag_value[0] if len(lag_value) > 0 else 0

    pred_data['sales_lag_7'] = pred_data.apply(
        lambda row: get_lag_sales(row['Date'], row['Product'], 7), axis=1
    )
    pred_data['sales_lag_30'] = pred_data.apply(
        lambda row: get_lag_sales(row['Date'], row['Product'], 30), axis=1
    )
    
    return pred_data

# --- 2. Shelf Optimization Logic ---
def get_shelf_recommendation(forecast_df, shelf_size):
    """
    Determines which products should be on the shelf and how much space 
    (represented by unit count) they should occupy based on predicted sales.
    """
    # 1. Rank products by predicted demand
    # Ensure sales are non-negative integers
    forecast_df['Predicted_Sales'] = np.maximum(0, np.round(forecast_df['Predicted_Sales'])).astype(int)
    ranked_products = forecast_df.sort_values(by='Predicted_Sales', ascending=False)
    
    # 2. Shelf Allocation: Allocate shelf space proportionally to forecasted demand
    # Top 5 products usually get prime shelf space
    top_k = min(5, len(ranked_products))
    top_products = ranked_products.head(top_k)
    
    total_top_sales = top_products['Predicted_Sales'].sum()
    
    if total_top_sales == 0:
        return ranked_products[['Product', 'Predicted_Sales']], "No sales predicted, evenly distributing shelf space."

    recommendations = []
    total_allocated_units = 0
    
    for _, row in top_products.iterrows():
        # Calculate proportional shelf units
        proportion = row['Predicted_Sales'] / total_top_sales
        allocated_units = max(1, int(proportion * shelf_size)) # Ensure at least 1 unit if product is recommended
        
        recommendations.append({
            'Product': row['Product'],
            'Predicted_Sales': row['Predicted_Sales'],
            'Shelf_Units': allocated_units
        })
        total_allocated_units += allocated_units
        
    # Adjust for over-allocation (due to rounding/min(1) rule)
    if total_allocated_units > shelf_size:
        adjustment = total_allocated_units - shelf_size
        # Simple adjustment: deduct from the highest selling product
        recommendations[0]['Shelf_Units'] -= adjustment
        recommendations[0]['Shelf_Units'] = max(1, recommendations[0]['Shelf_Units']) # Ensure it remains >= 1

    return pd.DataFrame(recommendations), "Shelf space allocated proportionally to predicted demand for the top selling products."

# --- 3. Inventory Optimization Logic ---
def get_inventory_suggestion(forecast_df, total_inventory_size, shelf_recommendations_df):
    """
    Suggests inventory stock based on 7-day predicted demand (Safety Stock)
    and remaining total inventory space.
    """
    # For a 7-day period, we estimate total required sales as 7x the daily forecast
    
    # Extract only the products that made it onto the shelf
    on_shelf_products = forecast_df[
        forecast_df['Product'].isin(shelf_recommendations_df['Product'])
    ].sort_values(by='Predicted_Sales', ascending=False)
    
    # Calculate 7-day predicted demand
    on_shelf_products['7_Day_Demand'] = on_shelf_products['Predicted_Sales'] * 7
    
    # Use 20% of the 7-day demand as safety stock (buffer for unexpected demand)
    on_shelf_products['Safety_Stock'] = (on_shelf_products['7_Day_Demand'] * 0.2).astype(int)
    
    # Total suggested stock = 7-Day Demand + Safety Stock
    on_shelf_products['Suggested_Stock'] = on_shelf_products['7_Day_Demand'] + on_shelf_products['Safety_Stock']

    total_suggested_stock = on_shelf_products['Suggested_Stock'].sum()
    
    suggestion_message = f"Total suggested inventory stock is {total_suggested_stock} units. Your provided total inventory capacity is {total_inventory_size} units."
    
    if total_suggested_stock > total_inventory_size:
        suggestion_message += "\nWARNING: Suggested stock exceeds your total inventory capacity. You may need to prioritize the highest demand products."
    
    return on_shelf_products[['Product', 'Predicted_Sales', '7_Day_Demand', 'Suggested_Stock']], suggestion_message

# --- 4. Main User Interaction ---
if __name__ == "__main__":
    
    print("="*60)
    print("  Demand Forecasting & Shelf Optimization Guide")
    print("="*60)
    
    # 1. Load Assets
    model, encoders, history_df = load_assets()
    
    # 2. Get User Input
    try:
        # Get target date
        input_date_str = input("Enter the DATE you want to forecast (YYYY-MM-DD): ")
        forecast_date = datetime.strptime(input_date_str, '%Y-%m-%d')
        
        # Get target country (case-insensitive check)
        available_countries = sorted(list(encoders['Country'].classes_))
        country_map = {c.lower(): c for c in available_countries}
        
        print("\nAvailable Countries:", ", ".join(available_countries))
        input_country_str = input("Enter the COUNTRY for the store: ").strip().lower()
        
        if input_country_str not in country_map:
            print(f"\nError: Country '{input_country_str}' not recognized. Please choose from the list.")
            exit()
            
        target_country = country_map[input_country_str]
        
        # Get store constraints
        shelf_size = int(input("Enter the total SHELF CAPACITY (number of display units): "))
        inventory_size = int(input("Enter the total WAREHOUSE/INVENTORY CAPACITY (total units): "))
        
    except ValueError:
        print("\nError: Invalid input for Date, Shelf Capacity, or Inventory Capacity.")
        exit()
    except Exception as e:
        print(f"\nAn unexpected input error occurred: {e}")
        exit()

    print("\n" + "="*60)
    print(f"FORECASTING FOR: {target_country} on {forecast_date.strftime('%Y-%m-%d')}")
    print("="*60)
    
    # 3. Prepare Data and Predict
    pred_data_prep = prepare_prediction_data(forecast_date, target_country, encoders, history_df)
    
    # Features used for prediction (must match training features)
    features = [
        'year', 'month', 'day', 'dayofweek', 'dayofyear', 'weekofyear',
        'sales_lag_7', 'sales_lag_30', 
        'Country_encoded', 'Product_encoded'
    ]
    
    predictions = model.predict(pred_data_prep[features])
    pred_data_prep['Predicted_Sales'] = predictions

    # 4. Shelf Optimization
    shelf_recommendations, shelf_message = get_shelf_recommendation(pred_data_prep, shelf_size)
    
    print("\n--- SHELF OPTIMIZATION RECOMMENDATION ---")
    print(shelf_message)
    print(f"Total Shelf Capacity: {shelf_size} units.")
    print(shelf_recommendations[['Product', 'Predicted_Sales', 'Shelf_Units']].to_string(index=False))
    
    # 5. Inventory Suggestion
    inventory_suggestions, inventory_message = get_inventory_suggestion(pred_data_prep, inventory_size, shelf_recommendations)
    
    print("\n--- INVENTORY STOCK SUGGESTION (7-Day Plan) ---")
    print(inventory_message)
    # Filter to show only the recommended products
    print(inventory_suggestions[['Product', 'Predicted_Sales', '7_Day_Demand', 'Suggested_Stock']].to_string(index=False))
    
    print("\n" + "="*60)
    print("  Optimization Complete.")
    print("="*60)
