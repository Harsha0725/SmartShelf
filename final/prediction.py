# import pandas as pd
# from serve import predict

# # Prediction date - e.g., today or any date
# pred_date = '2025-09-10'

# # Load historical sales and get unique store-item combos
# history_df = pd.read_csv('data/train.csv')
# history_df['date'] = pd.to_datetime(history_df['date'])

# unique_store_items = history_df[['store', 'item']].drop_duplicates()

# # Prepare batch prediction request DataFrame for all combos for pred_date
# request_df = unique_store_items.copy()
# request_df['date'] = pred_date

# # Predict demand for all store-item combos on pred_date
# predictions = predict(request_df, history_df)

# # Sort products by predicted sales descending to find high demand items
# top_demand = predictions.sort_values('pred_sales', ascending=False)

# print("Top 10 products in high demand across all stores:")
# print(top_demand.head(10)[['store', 'item', 'pred_sales']])

# # PS C:\Users\Yashraj\Desktop\prachi> python -u "c:\Users\Yashraj\Desktop\prachi\prediction.py"
# # Top 10 products in high demand across all stores:
# #         store  item  pred_sales
# # 664664      5    37   93.004729
# # 116864      5     7   90.864232
# # 113212      3     7   89.642406
# # 140602      8     8   88.485806
# # 661012      3    37   85.816729
# # 208164      5    12   85.422158
# # 129646      2     8   85.319955
# # 688402      8    38   84.707330
# # 706662      8    39   84.521686
# # 843612      3    47   84.079434
# # PS C:\Users\Yashraj\Desktop\prachi> 







# # 2nd
# import pandas as pd
# from serve import predict

# # Prediction dates for which you want forecasts
# prediction_dates = ['2025-09-10', '2025-09-11', '2025-09-12']

# # Load historical sales data
# history = pd.read_csv('data/train.csv')
# history['date'] = pd.to_datetime(history['date'])

# # Get unique store-item combinations
# unique_pairs = history[['store', 'item']].drop_duplicates()

# # Build prediction request DataFrame for each date and store-item combo
# request_list = []
# for pred_date in prediction_dates:
#     temp = unique_pairs.copy()
#     temp['date'] = pred_date
#     request_list.append(temp)

# batch_request = pd.concat(request_list, ignore_index=True)

# # Predict sales for all date and store-item combinations in batch
# batch_predictions = predict(batch_request, history)

# # For each date, print top 5 products predicted to be in high demand
# for date in prediction_dates:
#     top_items = batch_predictions[batch_predictions['date'] == date].sort_values('pred_sales', ascending=False)
#     print(f"Top 5 high-demand products for {date}:")
#     print(top_items.head(5)[['store', 'item', 'pred_sales']], "\n")



# 3rd
import pandas as pd
from serve import predict

def main():
    # Load historical sales data
    history = pd.read_csv('data/train.csv')
    history['date'] = pd.to_datetime(history['date'])

    # Get unique store-item combinations from history
    unique_pairs = history[['store', 'item']].drop_duplicates()

    # Prompt user for prediction date
    pred_date = input("Enter prediction date (YYYY-MM-DD): ").strip()

    # Prompt user if they want to filter by store (optional)
    store_input = input("Enter store number to filter by (or press Enter for all stores): ").strip()
    
    # Filter store-item pairs if a store number is provided
    if store_input:
        try:
            store_num = int(store_input)
            unique_pairs = unique_pairs[unique_pairs['store'] == store_num]
            if unique_pairs.empty:
                print(f"No data found for store {store_num}. Exiting.")
                return
        except ValueError:
            print("Invalid store number entered. Exiting.")
            return
    
    # Build prediction request DataFrame for the given date and store-item combos
    request_df = unique_pairs.copy()
    request_df['date'] = pred_date
    
    # Predict sales for the requested combos
    predictions = predict(request_df, history)
    
    # Sort predictions by predicted sales descending
    predictions_sorted = predictions.sort_values('pred_sales', ascending=False)
    
    # Show top 5 high-demand products on that date (and store if filtered)
    print(f"\nTop 5 high-demand products for {pred_date}" + (f" in store {store_num}" if store_input else " across all stores") + ":")
    print(predictions_sorted.head(5)[['store', 'item', 'pred_sales']])

if __name__ == "__main__":
    main()
