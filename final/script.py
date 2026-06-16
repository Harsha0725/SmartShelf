import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Product catalog typical for Indian retail
goods = [
    ("Basmati Rice 5kg", 170), ("Wheat Flour 10kg", 460), ("Sugar 1kg", 28), ("Sunflower Oil 1L", 35), ("Milk 500ml", 34), ("Butter 200g", 110), ("Cheese 200g", 180),
    ("Curd 500g", 130), ("Tea 250g", 142), ("Coffee 200g", 98), ("Eggs (12)", 94), ("Bread", 35), ("Bun Pack", 35), ("Tomato Ketchup", 40), ("Salt 1kg", 47),
    ("Poha 1kg", 18), ("Cornflakes 500g", 10), ("Atta 5kg", 170), ("Dal 1kg", 41), ("Chana 1kg", 142), ("Rajma 1kg", 98), ("Soap", 72), ("Shampoo", 120),
    ("Toothpaste", 32), ("Toothbrush", 41), ("Facewash", 120), ("Detergent", 120), ("Phenyl", 92), ("Room Freshener", 120), ("Biscuits", 53), ("Namkeen", 35),
    ("Maggie Noodles", 35), ("Chips Packet", 14), ("Juice 1L", 45), ("Cold Drink 1.25L", 45), ("Peanut Butter 340g", 60), ("Chocolates Bar", 35), ("Ice Cream 500ml", 35),
    ("Paneer 200g", 90), ("Mushroom pack", 22), ("Green Peas 500g", 50), ("Onion 1kg", 50), ("Potato 1kg", 60), ("Tomato 1kg", 110), ("Cauliflower", 90), ("Carrot 1kg", 50),
    ("Apple 1kg", 32), ("Banana Dozen", 50), ("Orange 1kg", 22), ("Pineapple", 50), ("Papaya 1kg", 90)
]

n_products = len(goods)
year = 2024
# Generate 1 year of sales for each product
dates = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31', freq='D')
data = []
np.random.seed(42)
for dt in dates:
    for prod, price in goods:
        # Simulate sales with mean and seasonality
        base = np.random.randint(8, 35)
        # Festive boost (Oct-Nov)
        if dt.month in [10, 11]: base += np.random.randint(6, 15)
        # Summer drinks boost
        if prod in ['Juice 1L', 'Cold Drink 1.25L'] and dt.month in [4, 5, 6]:
            base += np.random.randint(4, 18)
        # Winter drop for ice cream, drinks
        if prod in ['Ice Cream 500ml', 'Cold Drink 1.25L'] and dt.month in [12, 1, 2]:
            base -= np.random.randint(2, 14)
        # Smoothing
        quantity = max(1, int(base + np.random.normal(0, 4)))
        data.append([dt.strftime('%Y-%m-%d'), prod, quantity, price])
df = pd.DataFrame(data, columns=["Date","Product","Quantity","Price"])
df.to_csv("annual_sample_sales.csv", index=False)
df.head()
