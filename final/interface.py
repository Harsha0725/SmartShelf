import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
# import altair as alt  <-- REMOVED THIS (no longer needed)

# These lines are no longer needed if you're not importing local modules
# import sys
# import os
# sys.path.append(os.path.dirname(__file__))

st.set_page_config(
    page_title="Inventory Management System", 
    layout="wide", 
    initial_sidebar_state="expanded",
    page_icon="📊"
)

# ---------- Professional CSS (Enhanced) ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    body {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        /* New gradient - a bit brighter */
        background: linear-gradient(135deg, #2a5298 0%, #1e3c72 100%);
        padding: 40px 24px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .main-header h1 {
        font-weight: 700;
        font-size: 38px;
        margin-bottom: 8px;
        letter-spacing: -0.5px;
    }
    
    .main-header p {
        font-size: 18px;
        opacity: 0.9;
    }
    
    /* --- Alerts (Enhanced Colors) --- */
    .alert-critical, .alert-warning, .alert-success, .alert-info {
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
        border-left: 5px solid;
    }
    .alert-critical {
        background: #fdf2f2;
        border-color: #ef4444;
        color: #b91c1c;
    }
    .alert-critical h3 { color: #b91c1c; }
    
    .alert-warning {
        background: #fffbeb;
        border-color: #f59e0b;
        color: #b45309;
    }
    .alert-warning h3 { color: #b45309; }
    
    .alert-success {
        background: #f0fdf4;
        border-color: #22c55e;
        color: #15803d;
    }
    .alert-success h3 { color: #15803d; }
    
    .alert-info {
        background: #f0f9ff;
        border-color: #0ea5e9;
        color: #0369a1;
    }
    .alert-info h3 { color: #0369a1; }
    
    /* --- Metric Card (Enhanced) --- */
    .metric-card {
        background: white;
        padding: 24px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        border: 1px solid #e0e0e0;
        text-align: left;
        height: 100%;
    }
    
    /* --- Forecast Card (Enhanced) --- */
    .forecast-summary {
        background: #f3f8fe; /* Lighter solid background */
        padding: 24px;
        border-radius: 10px;
        margin: 12px 0;
        border-left: 4px solid #2196f3;
    }
    
    .forecast-number {
        font-size: 34px;
        font-weight: 700;
        color: #1976d2;
        margin: 4px 0 8px 0;
    }

    /* --- Tab Bar Styling (New & Improved Color) --- */
    [data-baseweb="tab-list"] {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 4px;
    }
    [data-baseweb="tab"] {
        background: #f8f9fa;
        border-radius: 6px;
        font-weight: 500;
        color: #4a5568; /* Softer gray for unselected */
    }
    /* --- THIS IS THE FIX --- */
    [data-baseweb="tab"][aria-selected="true"] {
        background: #1e3c72; /* Dark blue background */
        color: #ffffff;      /* White text */
        font-weight: 600;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ---------- Helper Functions ----------

def calculate_safety_stock(demand_std, lead_time_days=7, service_level=0.95):
    z_scores = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
    z = z_scores.get(service_level, 1.65)
    safety_stock = z * demand_std * np.sqrt(lead_time_days)
    return max(0, safety_stock)

def calculate_reorder_point(avg_daily_demand, lead_time_days, safety_stock):
    rop = (avg_daily_demand * lead_time_days) + safety_stock
    return max(0, rop)

def calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit):
    if holding_cost_per_unit <= 0:
        return 0
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)
    return max(0, eoq)

def abc_classification(df, value_col='inventory_value'):
    df = df.sort_values(value_col, ascending=False).reset_index(drop=True)
    df['cumulative_value'] = df[value_col].cumsum()
    df['cumulative_pct'] = df['cumulative_value'] / df[value_col].sum() * 100
    
    conditions = [
        df['cumulative_pct'] <= 70,
        df['cumulative_pct'] <= 90,
        df['cumulative_pct'] > 90
    ]
    choices = ['A', 'B', 'C']
    df['priority'] = np.select(conditions, choices, default='C')
    return df

def process_uploaded_data(df):
    try:
        df.columns = df.columns.str.lower().str.strip()
        
        date_cols = [col for col in df.columns if 'date' in col]
        if not date_cols:
            st.error("Error: Please include a date column in your file")
            return None
        
        df['date'] = pd.to_datetime(df[date_cols[0]], errors='coerce')
        df = df.dropna(subset=['date'])
        
        if len(df) == 0:
            st.error("Error: No valid dates found")
            return None
        
        item_cols = [col for col in df.columns if any(x in col for x in ['item', 'product', 'sku', 'store'])]
        if not item_cols:
            st.error("Error: Please include a product/item column")
            return None
        
        item_col = item_cols[0]
        df['item_id'] = df[item_col].astype(str)
        
        qty_cols = [col for col in df.columns if any(x in col for x in ['sales', 'quantity', 'qty', 'demand'])]
        if not qty_cols:
            st.error("Error: Please include a sales/quantity column")
            return None
        
        df['quantity'] = pd.to_numeric(df[qty_cols[0]], errors='coerce').fillna(0)
        
        cost_cols = [col for col in df.columns if any(x in col for x in ['cost', 'price'])]
        if cost_cols:
            df['unit_cost'] = pd.to_numeric(df[cost_cols[0]], errors='coerce').fillna(10.0)
        else:
            df['unit_cost'] = 10.0
        
        return df[['date', 'item_id', 'quantity', 'unit_cost']]
    
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def generate_forecasts_improved(df, forecast_days=30):
    """
    Improved forecasting using exponential smoothing with trend
    Uses ALL historical data, not just recent period
    """
    forecasts = []
    
    for item_id in df['item_id'].unique():
        item_data = df[df['item_id'] == item_id].sort_values('date')
        
        if len(item_data) < 14:  # Need at least 2 weeks of data
            continue
        
        # Calculate trend from full history
        quantities = item_data['quantity'].values
        days = np.arange(len(quantities))
        
        # Simple linear trend
        if len(quantities) > 30:
            trend_coef = np.polyfit(days, quantities, 1)[0]
        else:
            trend_coef = 0
        
        # Exponential smoothing parameters
        alpha = 0.3  # Smoothing for level
        beta = 0.1   # Smoothing for trend
        
        # Initialize
        level = quantities[0]
        trend = trend_coef
        
        # Smooth the historical data
        for qty in quantities:
            last_level = level
            level = alpha * qty + (1 - alpha) * (level + trend)
            trend = beta * (level - last_level) + (1 - beta) * trend
        
        # Generate forecasts
        last_date = item_data['date'].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=forecast_days, freq='D')
        
        for i, future_date in enumerate(future_dates):
            forecast_value = level + trend * (i + 1)
            forecast_value = max(0, forecast_value)  # No negative forecasts
            
            forecasts.append({
                'date': future_date,
                'item_id': item_id,
                'forecasted_quantity': forecast_value
            })
    
    return pd.DataFrame(forecasts)

def calculate_inventory_metrics(df, forecast_days=30, lead_time=7, service_level=0.95, 
                                  ordering_cost=50, holding_cost_pct=0.20):
    metrics = []
    
    for item_id in df['item_id'].unique():
        item_data = df[df['item_id'] == item_id].sort_values('date')
        
        if len(item_data) < 7:
            continue
        
        avg_daily_demand = item_data['quantity'].mean()
        std_daily_demand = item_data['quantity'].std()
        unit_cost = item_data['unit_cost'].iloc[0]
        
        # Use recent data for forecast
        recent_demand = item_data.tail(60)['quantity'].mean() if len(item_data) >= 60 else avg_daily_demand
        forecasted_demand = recent_demand * forecast_days
        
        safety_stock = calculate_safety_stock(std_daily_demand, lead_time, service_level)
        reorder_point = calculate_reorder_point(avg_daily_demand, lead_time, safety_stock)
        
        annual_demand = avg_daily_demand * 365
        holding_cost_per_unit = unit_cost * holding_cost_pct
        eoq = calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
        
        # Simulate current stock
        current_stock = avg_daily_demand * 14 + np.random.uniform(-5, 15)
        current_stock = max(0, current_stock)
        
        inventory_value = current_stock * unit_cost
        
        if current_stock <= safety_stock:
            status = "Critical"
        elif current_stock <= reorder_point:
            status = "Low"
        else:
            status = "Healthy"
        
        if current_stock <= reorder_point:
            order_qty = max(eoq, reorder_point - current_stock + safety_stock)
            order_suggestion = f"Order {order_qty:.0f} units"
        else:
            order_qty = 0
            order_suggestion = "No order needed"
        
        # Calculate trend using last 30 days vs previous 30 days
        if len(item_data) >= 60:
            recent_avg = item_data.tail(30)['quantity'].mean()
            previous_avg = item_data.tail(60).head(30)['quantity'].mean()
            trend_score = ((recent_avg - previous_avg) / previous_avg * 100) if previous_avg > 0 else 0
        else:
            trend_score = 0
        
        metrics.append({
            'item_id': item_id,
            'current_stock': round(current_stock, 1),
            'avg_daily_sales': round(avg_daily_demand, 1),
            'next_30_days_forecast': round(forecasted_demand, 0),
            'minimum_stock': round(safety_stock, 0),
            'reorder_at': round(reorder_point, 0),
            'order_quantity': round(order_qty, 0),
            'unit_cost': round(unit_cost, 2),
            'inventory_value': round(inventory_value, 2),
            'status': status,
            'order_suggestion': order_suggestion,
            'trend_score': round(trend_score, 1)
        })
    
    return pd.DataFrame(metrics)

# ---------- Main App ----------

st.markdown("""
<div class="main-header">
    <h1>Inventory Management System</h1>
    <p>Demand Forecasting & Stock Optimization Platform</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
st.sidebar.title("Settings")

data_source = st.sidebar.radio(
    "Data Source",
    ["Upload Sales File", "Use Sample Data"],
    help="Upload your CSV/Excel file or use sample data"
)

st.sidebar.markdown("### Stock Control")
control_level = st.sidebar.radio(
    "Control Level",
    ["Standard", "Balanced", "Strict"],
    index=1
)

if control_level == "Standard":
    service_level = 0.90
    lead_time = 10
elif control_level == "Balanced":
    service_level = 0.95
    lead_time = 7
else:
    service_level = 0.99
    lead_time = 5

st.sidebar.info(f"Service Level: {service_level*100}%")

st.sidebar.markdown("### Forecast Period")
forecast_days = st.sidebar.select_slider(
    "Days to Forecast",
    options=[7, 14, 30, 60, 90],
    value=30
)

with st.sidebar.expander("Advanced"):
    lead_time = st.slider("Lead Time (days)", 1, 30, lead_time)
    ordering_cost = st.number_input("Ordering Cost (₹)", value=50.0, min_value=0.0)
    holding_cost_pct = st.slider("Holding Cost (%/year)", 0.0, 1.0, 0.20, 0.05)

# ---------- Data Loading ----------
df_processed = None

if data_source == "Upload Sales File":
    st.markdown("### Upload Historical Sales Data")
    
    with st.expander("File Format Requirements"):
        st.markdown("""
        Required columns: **Date, Product, Quantity, Price**
        
        For accurate forecasting, provide at least 3 months of data (ideally 1 year)
        
        Example format:
        ```
        Date,Product,Quantity,Price
        2024-01-01,Milk 1L,25,30
        2024-01-02,Milk 1L,28,30
        ```
        """)
    
    uploaded_file = st.file_uploader("Choose CSV or Excel file", type=['csv', 'xlsx'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_raw = pd.read_csv(uploaded_file)
            else:
                df_raw = pd.read_excel(uploaded_file)
            
            st.success(f"File loaded: {len(df_raw)} records")
            
            with st.expander("Data Preview"):
                st.dataframe(df_raw.head(10))
            
            df_processed = process_uploaded_data(df_raw)
            
            if df_processed is not None:
                date_range = f"{df_processed['date'].min().strftime('%Y-%m-%d')} to {df_processed['date'].max().strftime('%Y-%m-%d')}"
                st.success(f"Processed: {df_processed['item_id'].nunique()} products | {len(df_processed)} records | {date_range}")
        except Exception as e:
            st.error(f"Error: {str(e)}")

else:  # Sample Data
    st.info("Using sample data (1 year of sales history)")
    
    @st.cache_data
    def generate_sample_data():
        np.random.seed(42)
        start_date = datetime(2024, 10, 1)
        end_date = datetime(2025, 10, 25)
        dates = pd.date_range(start_date, end_date, freq='D')
        
        items = ["Milk 1L", "Bread", "Eggs (12)", "Rice 5kg", "Cooking Oil", 
                 "Sugar 1kg", "Tea 250g", "Coffee 200g", "Butter 200g", "Cheese 200g",
                 "Paneer 200g", "Curd 500g", "Atta 5kg", "Dal 1kg", "Salt 1kg",
                 "Biscuits", "Maggi", "Chips", "Soap", "Toothpaste"]
        
        data = []
        for item in items:
            base_demand = np.random.uniform(15, 40)
            for date in dates:
                day_of_year = date.timetuple().tm_yday
                seasonal = 1 + 0.2 * np.sin(2 * np.pi * day_of_year / 365)
                weekly = 1.15 if date.weekday() >= 5 else 1.0
                trend = 1 + ((date - start_date).days / 365) * 0.1
                noise = np.random.normal(1, 0.15)
                
                quantity = base_demand * seasonal * weekly * trend * noise
                quantity = max(5, round(quantity, 1))
                unit_cost = np.random.uniform(25, 150)
                
                data.append({
                    'date': date,
                    'item_id': item,
                    'quantity': quantity,
                    'unit_cost': round(unit_cost, 2)
                })
        
        return pd.DataFrame(data)
    
    df_processed = generate_sample_data()
    st.success(f"Sample data: {df_processed['item_id'].nunique()} products, 1 year history")

# ---------- Analysis ----------
if df_processed is not None and len(df_processed) > 0:
    
    with st.spinner("Analyzing data and generating forecasts..."):
        forecast_df = generate_forecasts_improved(df_processed, forecast_days)
        metrics_df = calculate_inventory_metrics(
            df_processed,
            forecast_days=forecast_days,
            lead_time=lead_time,
            service_level=service_level,
            ordering_cost=ordering_cost,
            holding_cost_pct=holding_cost_pct
        )
    
    if len(metrics_df) > 0:
        metrics_df = abc_classification(metrics_df, 'inventory_value')
        
        tab1, tab2, tab3, tab4 = st.tabs([
            "Action Items",
            "Forecasting",
            "Inventory Status",
            "Analytics"
        ])
        
        # TAB 1: Action Items
        with tab1:
            st.header("Required Actions")
            
            critical = metrics_df[metrics_df['status'] == 'Critical']
            low = metrics_df[metrics_df['status'] == 'Low']
            need_order = metrics_df[metrics_df['order_quantity'] > 0]
            
            if len(critical) > 0:
                st.markdown(f"""
                <div class="alert-critical">
                    <h3>Critical Stock Alert: {len(critical)} items</h3>
                    <p>Immediate ordering required to prevent stockouts</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.dataframe(
                    critical[['item_id', 'current_stock', 'order_suggestion', 'order_quantity', 'unit_cost']],
                    use_container_width=True
                )
            
            if len(low) > 0:
                st.markdown(f"""
                <div class="alert-warning">
                    <h3>Low Stock Warning: {len(low)} items</h3>
                    <p>Plan restocking within next few days</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.dataframe(
                    low[['item_id', 'current_stock', 'reorder_at', 'order_quantity']].head(10),
                    use_container_width=True
                )
            
            if len(need_order) > 0:
                st.markdown("---")
                st.subheader("Purchase Order Summary")
                
                shopping_list = need_order[['item_id', 'order_quantity', 'unit_cost']].copy()
                shopping_list['total_cost'] = shopping_list['order_quantity'] * shopping_list['unit_cost']
                shopping_list.columns = ['Product', 'Quantity', 'Unit Price (₹)', 'Total (₹)']
                
                st.dataframe(shopping_list, use_container_width=True)
                
                total = shopping_list['Total (₹)'].sum()
                st.markdown(f"**Total Order Value: ₹{total:,.2f}**")
                
                csv = shopping_list.to_csv(index=False)
                st.download_button(
                    "Download Purchase Order",
                    csv,
                    f"purchase_order_{datetime.now().strftime('%Y%m%d')}.csv",
                    "text/csv",
                    use_container_width=True
                )
            else:
                st.markdown("""
                <div class="alert-success">
                    <h3>All Stock Levels Healthy</h3>
                    <p>No immediate action required</p>
                </div>
                """, unsafe_allow_html=True)
        
        # TAB 2: Forecasting
        with tab2:
            st.header("Sales Forecasting")
            st.markdown(f"Predictions for next **{forecast_days} days** based on historical trends")
            
            if len(forecast_df) > 0:
                # Summary
                total_forecast = forecast_df['forecasted_quantity'].sum()
                daily_avg = total_forecast / forecast_days
                items_forecasted = forecast_df['item_id'].nunique()
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="forecast-summary">
                        <h4>Total Forecast</h4>
                        <div class="forecast-number">{total_forecast:,.0f}</div>
                        <p>units over {forecast_days} days</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="forecast-summary">
                        <h4>Daily Average</h4>
                        <div class="forecast-number">{daily_avg:,.0f}</div>
                        <p>units per day</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class="forecast-summary">
                        <h4>Products</h4>
                        <div class="forecast-number">{items_forecasted}</div>
                        <p>items analyzed</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Top products
                st.subheader("Top Products by Forecast")
                
                top_forecast = forecast_df.groupby('item_id')['forecasted_quantity'].sum().nlargest(15).reset_index()
                top_forecast.columns = ['Product', 'Expected Sales']
                top_forecast['Expected Sales'] = top_forecast['Expected Sales'].round(0)
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.bar_chart(top_forecast.set_index('Product')['Expected Sales'], height=400)
                
                with col2:
                    st.dataframe(top_forecast.head(10), use_container_width=True, hide_index=True, height=400)
                
                # --- vvvvv ENTIRE PLOTTING BLOCK REMOVED vvvvv ---
                
                # st.markdown("---")
                # 
                # # Historical vs Forecast
                # st.subheader("Historical vs Forecast Comparison")
                #
                # ... (all the Altair chart code was here) ...
                #
                # st.info("📊 **Historical Sales** (solid line) | **Future Forecast** (dashed line) | **Forecast Start** (red line)")

                # --- ^^^^^ ENTIRE PLOTTING BLOCK REMOVED ^^^^^ ---
                
                # Detailed table
                st.markdown("---")
                st.subheader("Detailed Forecast Data")
                
                forecast_summary = forecast_df.groupby('item_id').agg({
                    'forecasted_quantity': ['mean', 'sum']
                }).reset_index()
                forecast_summary.columns = ['Product', 'Daily Average', 'Total Forecast']
                forecast_summary = forecast_summary.round(1)
                
                st.dataframe(forecast_summary, use_container_width=True, height=400)
                
                # Download
                csv_forecast = forecast_df.to_csv(index=False)
                st.download_button(
                    "Download Forecast Data",
                    csv_forecast,
                    f"forecast_{datetime.now().strftime('%Y%m%d')}.csv",
                    "text/csv"
                )
        
        # TAB 3: Inventory
        with tab3:
            st.header("Current Inventory Status")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <p style="font-size: 16px; color: #555; margin-bottom: 8px;">Total Products</p>
                    <p style="font-size: 32px; font-weight: 600; color: #1e3c72; margin-bottom: 0;">{len(metrics_df)}</p>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <p style="font-size: 16px; color: #555; margin-bottom: 8px;">Critical Items</p>
                    <p style="font-size: 32px; font-weight: 600; color: #b91c1c; margin-bottom: 0;">{len(metrics_df[metrics_df['status'] == 'Critical'])}</p>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <p style="font-size: 16px; color: #555; margin-bottom: 8px;">Inventory Value</p>
                    <p style="font-size: 32px; font-weight: 600; color: #15803d; margin-bottom: 0;">₹{metrics_df['inventory_value'].sum():,.0f}</p>
                </div>
                """, unsafe_allow_html=True)
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <p style="font-size: 16px; color: #555; margin-bottom: 8px;">Order Value</p>
                    <p style="font-size: 32px; font-weight: 600; color: #b45309; margin-bottom: 0;">₹{(metrics_df['order_quantity'] * metrics_df['unit_cost']).sum():,.0f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            with col1:
                status_filter = st.multiselect(
                    "Filter by Status",
                    ["Healthy", "Low", "Critical"],
                    ["Healthy", "Low", "Critical"]
                )
            with col2:
                search = st.text_input("Search Product", "")
            
            filtered = metrics_df[metrics_df['status'].isin(status_filter)]
            if search:
                filtered = filtered[filtered['item_id'].str.contains(search, case=False, na=False)]
            
            display_df = filtered[['item_id', 'status', 'current_stock', 'avg_daily_sales', 'reorder_at', 'order_quantity', 'priority']].copy()
            display_df.columns = ['Product', 'Status', 'Current Stock', 'Daily Sales', 'Reorder Point', 'Order Qty', 'Priority']
            
            st.dataframe(display_df.sort_values('Priority'), use_container_width=True, height=500)
            
            csv = filtered.to_csv(index=False)
            st.download_button(
                "Download Inventory Report",
                csv,
                f"inventory_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv"
            )
        
        # TAB 4: Analytics
        with tab4:
            st.header("Sales Analytics")
            
            # Trend analysis
            st.subheader("Trending Products")
            st.markdown("Based on sales change in the last 30 days vs. the previous 30 days.")
            
            trending = metrics_df.sort_values('trend_score', ascending=False)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Top Growing Products**")
                growing = trending.head(10)[['item_id', 'trend_score', 'avg_daily_sales']]
                growing.columns = ['Product', 'Trend %', 'Daily Sales']
                st.dataframe(growing, use_container_width=True, hide_index=True)
            
            with col2:
                st.markdown("**Declining Products**")
                declining = trending.tail(10)[['item_id', 'trend_score', 'avg_daily_sales']]
                declining.columns = ['Product', 'Trend %', 'Daily Sales']
                st.dataframe(declining.sort_values('Trend %', ascending=True), use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # ABC Analysis
            st.subheader("ABC Classification")
            
            abc_summary = metrics_df.groupby('priority').agg({
                'item_id': 'count',
                'inventory_value': 'sum'
            }).reset_index()
            abc_summary.columns = ['Class', 'Item Count', 'Total Value (₹)']
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.bar_chart(abc_summary.set_index('Class')['Total Value (₹)'])
            
            with col2:
                st.dataframe(abc_summary, use_container_width=True, hide_index=True)
                st.markdown("""
                **Classification:**
                - **A**: Top 70% value (High priority)
                - **B**: Next 20% value (Medium)
                - **C**: Bottom 10% value (Low)
                """)

else:
    st.markdown("""
    <div class="alert-info">
        <h3>Getting Started</h3>
        <p>Upload your sales data or use sample data to begin analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### Instructions
    1. Upload CSV/Excel file with sales history (minimum 3 months recommended)
    2. System will analyze trends and generate forecasts
    3. Review action items and download reports
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Inventory Management System | Data-Driven Stock Control</p>
</div>
""", unsafe_allow_html=True)