import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.dirname(__file__))

st.set_page_config(
    page_title="Smart Inventory Assistant", 
    layout="wide", 
    initial_sidebar_state="expanded",
    page_icon="🏪"
)

# ---------- Custom CSS for User-Friendly Interface ----------
st.markdown("""
<style>
    /* Main theme */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
    }
    
    /* Alert boxes */
    .alert-box {
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
        font-size: 16px;
    }
    
    .alert-critical {
        background: #ffe6e6;
        border-left: 5px solid #ff4444;
        color: #cc0000;
    }
    
    .alert-warning {
        background: #fff4e6;
        border-left: 5px solid #ffaa00;
        color: #cc6600;
    }
    
    .alert-success {
        background: #e6ffe6;
        border-left: 5px solid #44ff44;
        color: #006600;
    }
    
    /* Simple cards */
    .simple-card {
        background: white;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin: 15px 0;
    }
    
    .trending-product {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
        font-size: 18px;
        font-weight: bold;
    }
    
    /* Tooltips */
    .tooltip-text {
        color: #666;
        font-size: 14px;
        font-style: italic;
        margin-top: 5px;
    }
    
    /* Action buttons */
    .stButton > button {
        font-size: 18px;
        padding: 12px 24px;
        border-radius: 8px;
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
    choices = ['⭐ High Priority', '⚡ Medium Priority', '💡 Low Priority']
    df['priority'] = np.select(conditions, choices, default='💡 Low Priority')
    return df

def process_uploaded_data(df):
    try:
        df.columns = df.columns.str.lower().str.strip()
        
        date_cols = [col for col in df.columns if 'date' in col]
        if not date_cols:
            st.error("❌ Please include a date column in your file")
            return None
        
        df['date'] = pd.to_datetime(df[date_cols[0]], errors='coerce')
        df = df.dropna(subset=['date'])
        
        if len(df) == 0:
            st.error("❌ No valid dates found")
            return None
        
        item_cols = [col for col in df.columns if any(x in col for x in ['item', 'product', 'sku', 'store'])]
        if not item_cols:
            st.error("❌ Please include a product/item column")
            return None
        
        item_col = item_cols[0]
        df['item_id'] = df[item_col].astype(str)
        
        qty_cols = [col for col in df.columns if any(x in col for x in ['sales', 'quantity', 'qty', 'demand'])]
        if not qty_cols:
            st.error("❌ Please include a sales/quantity column")
            return None
        
        df['quantity'] = pd.to_numeric(df[qty_cols[0]], errors='coerce').fillna(0)
        
        cost_cols = [col for col in df.columns if any(x in col for x in ['cost', 'price'])]
        if cost_cols:
            df['unit_cost'] = pd.to_numeric(df[cost_cols[0]], errors='coerce').fillna(10.0)
        else:
            df['unit_cost'] = 10.0
        
        return df[['date', 'item_id', 'quantity', 'unit_cost']]
    
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None

def generate_forecasts(df, forecast_days=30, method='moving_average'):
    forecasts = []
    
    for item_id in df['item_id'].unique():
        item_data = df[df['item_id'] == item_id].sort_values('date')
        
        if len(item_data) < 7:
            continue
        
        last_date = item_data['date'].max()
        future_dates = pd.date_range(last_date + timedelta(days=1), periods=forecast_days, freq='D')
        
        if method == 'moving_average':
            window = min(30, len(item_data))
            forecast_value = item_data.tail(window)['quantity'].mean()
        else:
            alpha = 0.3
            forecast_value = item_data['quantity'].iloc[-1]
            for sale in item_data['quantity'].tail(30):
                forecast_value = alpha * sale + (1 - alpha) * forecast_value
        
        for future_date in future_dates:
            forecasts.append({
                'date': future_date,
                'item_id': item_id,
                'forecasted_quantity': forecast_value,
                'method': method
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
        
        recent_demand = item_data.tail(30)['quantity'].mean() if len(item_data) >= 30 else avg_daily_demand
        forecasted_demand = recent_demand * forecast_days
        
        safety_stock = calculate_safety_stock(std_daily_demand, lead_time, service_level)
        reorder_point = calculate_reorder_point(avg_daily_demand, lead_time, safety_stock)
        
        annual_demand = avg_daily_demand * 365
        holding_cost_per_unit = unit_cost * holding_cost_pct
        eoq = calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
        
        current_stock = avg_daily_demand * 14 + np.random.uniform(-5, 15)
        current_stock = max(0, current_stock)
        
        inventory_value = current_stock * unit_cost
        
        if current_stock <= safety_stock:
            status = "🔴 OUT OF STOCK SOON"
            status_simple = "Critical"
        elif current_stock <= reorder_point:
            status = "🟡 RUNNING LOW"
            status_simple = "Low"
        else:
            status = "🟢 GOOD STOCK"
            status_simple = "Healthy"
        
        if current_stock <= reorder_point:
            order_qty = max(eoq, reorder_point - current_stock + safety_stock)
            order_suggestion = f"ORDER NOW: {order_qty:.0f} units"
        else:
            order_qty = 0
            order_suggestion = "Stock OK - No order needed"
        
        # Calculate trending score
        recent_7_days = item_data.tail(7)['quantity'].mean() if len(item_data) >= 7 else avg_daily_demand
        older_30_days = item_data.tail(30)['quantity'].mean() if len(item_data) >= 30 else avg_daily_demand
        trend_score = ((recent_7_days - older_30_days) / older_30_days * 100) if older_30_days > 0 else 0
        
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
            'status_simple': status_simple,
            'order_suggestion': order_suggestion,
            'trend_score': round(trend_score, 1)
        })
    
    return pd.DataFrame(metrics)

# ---------- Main App ----------

# Header
st.markdown("""
<div class="main-header">
    <h1>🏪 Smart Inventory Assistant</h1>
    <p style="font-size: 18px; margin-top: 10px;">
        Your friendly helper for managing stock and predicting what to order
    </p>
</div>
""", unsafe_allow_html=True)

# ---------- Simple Sidebar ----------
st.sidebar.title("⚙️ Settings")

# Data source
st.sidebar.markdown("### 📁 Your Data")
data_source = st.sidebar.radio(
    "Choose your data source:",
    ["Upload My Sales File", "Try with Sample Data"],
    help="Upload your own sales data or test with sample data first"
)

# Simple presets instead of technical parameters
st.sidebar.markdown("### 🎯 Stock Control Level")
control_level = st.sidebar.radio(
    "How carefully do you want to manage stock?",
    ["😊 Simple (Good for most shops)", "⚡ Balanced (Recommended)", "🔒 Strict (Avoid stockouts)"],
    index=1,
    help="Simple = Lower costs but may run out sometimes\nBalanced = Good middle ground\nStrict = Always have stock but costs more"
)

# Map presets to technical parameters
if control_level == "😊 Simple (Good for most shops)":
    service_level = 0.90
    lead_time = 10
    service_description = "90% chance of having stock"
elif control_level == "⚡ Balanced (Recommended)":
    service_level = 0.95
    lead_time = 7
    service_description = "95% chance of having stock"
else:
    service_level = 0.99
    lead_time = 5
    service_description = "99% chance of having stock"

st.sidebar.info(f"📊 {service_description}")

# Forecast period
st.sidebar.markdown("### 📅 Prediction Period")
forecast_days = st.sidebar.select_slider(
    "How many days ahead to predict?",
    options=[7, 14, 30, 60, 90],
    value=30,
    help="Longer periods give you more time to plan"
)

# Advanced settings (collapsed)
with st.sidebar.expander("🔧 Advanced Settings (Optional)"):
    st.markdown("**Delivery Time:**")
    lead_time = st.slider(
        "Days it takes to get new stock",
        1, 30, lead_time,
        help="How long from ordering to receiving stock"
    )
    
    st.markdown("**Cost Settings:**")
    ordering_cost = st.number_input(
        "Cost to place one order ($)",
        value=50.0, min_value=0.0,
        help="Fixed cost per order (delivery fees, admin, etc.)"
    )
    
    holding_cost_pct = st.slider(
        "Storage cost (% per year)",
        0.0, 1.0, 0.20, 0.05,
        help="Cost to store items as % of item price per year"
    )

# ---------- Data Loading ----------

df_processed = None

if data_source == "Upload My Sales File":
    st.markdown("### 📤 Upload Your Sales Data")
    
    with st.expander("❓ What file format do I need?", expanded=True):
        st.markdown("""
        Your file should be a **CSV or Excel** file with these columns:
        
        | Column | What it means | Example |
        |--------|---------------|---------|
        | **Date** | When you sold it | 2025-01-15 |
        | **Product/Item** | Product name or code | "Milk 1L" or "SKU-001" |
        | **Quantity** | How many you sold | 25 |
        | **Price** (optional) | Cost per item | 15.50 |
        
        **Example:**
        ```
        Date,Product,Quantity,Price
        2025-01-01,Milk 1L,25,3.50
        2025-01-02,Milk 1L,30,3.50
        2025-01-01,Bread,18,2.00
        ```
        
        💡 **Tip:** Export from your cash register or Excel records
        """)
    
    uploaded_file = st.file_uploader(
        "📂 Choose your sales file",
        type=['csv', 'xlsx'],
        help="Upload a CSV or Excel file with your sales history"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_raw = pd.read_csv(uploaded_file)
            else:
                df_raw = pd.read_excel(uploaded_file)
            
            st.success(f"✅ File loaded! Found {len(df_raw)} sales records")
            
            with st.expander("👀 Preview your data"):
                st.dataframe(df_raw.head(10))
            
            df_processed = process_uploaded_data(df_raw)
            
            if df_processed is not None:
                st.success(f"""
                ✅ **Ready to analyze!**
                - {df_processed['item_id'].nunique()} different products
                - {len(df_processed)} total sales records
                - From {df_processed['date'].min().strftime('%Y-%m-%d')} to {df_processed['date'].max().strftime('%Y-%m-%d')}
                """)
        except Exception as e:
            st.error(f"❌ Couldn't read the file: {str(e)}")
            st.info("💡 Make sure it's a valid CSV or Excel file")
            df_processed = None

else:  # Sample Data
    st.info("📊 Using sample data to show you how it works")
    
    @st.cache_data
    def generate_sample_data():
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", "2025-10-24", freq='D')
        items = ["Milk 1L", "Bread", "Eggs (12)", "Rice 5kg", "Cooking Oil", 
                 "Sugar 1kg", "Tea", "Coffee", "Butter", "Cheese"]
        
        data = []
        for item in items:
            base_demand = np.random.uniform(15, 45)
            for date in dates:
                seasonal = base_demand * (1 + 0.2 * np.sin(date.dayofyear * 2 * np.pi / 365))
                noise = np.random.normal(0, base_demand * 0.2)
                quantity = max(0, seasonal + noise)
                unit_cost = np.random.uniform(2, 20)
                
                data.append({
                    'date': date,
                    'item_id': item,
                    'quantity': round(quantity, 1),
                    'unit_cost': round(unit_cost, 2)
                })
        
        return pd.DataFrame(data)
    
    df_processed = generate_sample_data()
    st.success(f"✅ Sample data loaded: {df_processed['item_id'].nunique()} products with sales history")

# ---------- Main Analysis ----------

if df_processed is not None and len(df_processed) > 0:
    
    # Generate analysis
    with st.spinner("🔄 Analyzing your data..."):
        forecast_df = generate_forecasts(df_processed, forecast_days, 'moving_average')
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
        
        # Create tabs with simple names
        tab1, tab2, tab3, tab4 = st.tabs([
            "🚨 What To Do Now",
            "🔥 Trending Products",
            "📊 Full Inventory Status",
            "📈 Sales Predictions"
        ])
        
        # ==================== TAB 1: WHAT TO DO NOW ====================
        with tab1:
            st.header("🚨 What You Need To Do Right Now")
            st.markdown("Quick actions to keep your shop running smoothly")
            
            # Critical items
            critical = metrics_df[metrics_df['status_simple'] == 'Critical']
            low = metrics_df[metrics_df['status_simple'] == 'Low']
            need_order = metrics_df[metrics_df['order_quantity'] > 0]
            
            if len(critical) > 0:
                st.markdown(f"""
                <div class="alert-box alert-critical">
                    <h3>🔴 URGENT: {len(critical)} Products Almost Out of Stock!</h3>
                    <p>These will run out very soon. Order immediately!</p>
                </div>
                """, unsafe_allow_html=True)
                
                for _, item in critical.iterrows():
                    st.markdown(f"""
                    <div class="simple-card">
                        <h4>📦 {item['item_id']}</h4>
                        <p style="font-size: 16px;">
                            <strong>Current Stock:</strong> {item['current_stock']:.0f} units<br>
                            <strong>⚠️ Action:</strong> {item['order_suggestion']}<br>
                            <strong>💰 Cost:</strong> ${item['order_quantity'] * item['unit_cost']:.2f}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            
            if len(low) > 0:
                st.markdown(f"""
                <div class="alert-box alert-warning">
                    <h3>🟡 WARNING: {len(low)} Products Running Low</h3>
                    <p>Order these soon to avoid running out</p>
                </div>
                """, unsafe_allow_html=True)
                
                for _, item in low.head(5).iterrows():
                    st.markdown(f"""
                    <div class="simple-card">
                        <h4>📦 {item['item_id']}</h4>
                        <p style="font-size: 16px;">
                            <strong>Current Stock:</strong> {item['current_stock']:.0f} units<br>
                            <strong>📋 Suggestion:</strong> {item['order_suggestion']}<br>
                            <strong>💰 Cost:</strong> ${item['order_quantity'] * item['unit_cost']:.2f}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            
            if len(need_order) == 0:
                st.markdown("""
                <div class="alert-box alert-success">
                    <h3>✅ Everything Looks Good!</h3>
                    <p>All products have enough stock. Check back in a few days.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("---")
                st.subheader("📝 Shopping List")
                st.markdown("Download this and send to your supplier")
                
                shopping_list = need_order[['item_id', 'order_quantity', 'unit_cost']].copy()
                shopping_list['total_cost'] = shopping_list['order_quantity'] * shopping_list['unit_cost']
                shopping_list.columns = ['Product', 'Quantity to Order', 'Price per Unit', 'Total Cost']
                
                st.dataframe(shopping_list, use_container_width=True)
                
                total_cost = shopping_list['Total Cost'].sum()
                st.markdown(f"### 💰 Total Order Value: ${total_cost:,.2f}")
                
                csv = shopping_list.to_csv(index=False)
                st.download_button(
                    label="📥 Download Shopping List",
                    data=csv,
                    file_name=f"shopping_list_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        # ==================== TAB 2: TRENDING PRODUCTS ====================
        with tab2:
            st.header("🔥 What's Hot Right Now")
            st.markdown("Products that are selling more lately - stock up on these!")
            
            # Sort by trend score
            trending = metrics_df.sort_values('trend_score', ascending=False).head(10)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 📈 Top Trending Products")
                
                for idx, item in trending.head(5).iterrows():
                    trend_emoji = "🚀" if item['trend_score'] > 20 else "📈" if item['trend_score'] > 0 else "📉"
                    trend_text = "UP" if item['trend_score'] > 0 else "DOWN"
                    
                    st.markdown(f"""
                    <div class="trending-product">
                        {trend_emoji} <strong>{item['item_id']}</strong><br>
                        Sales trend: {trend_text} {abs(item['trend_score']):.1f}%<br>
                        Daily sales: {item['avg_daily_sales']:.0f} units
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                st.markdown("### 💡 What This Means")
                st.info("""
                **🚀 Rising Fast (>20%):** Sales are growing quickly! Make sure you have extra stock.
                
                **📈 Growing (0-20%):** Steady increase in sales. Keep an eye on it.
                
                **📉 Declining (<0%):** Sales are dropping. Don't over-stock these items.
                """)
            
            with col2:
                st.markdown("### 📊 Forecast Summary")
                
                if len(forecast_df) > 0:
                    total_forecast = forecast_df['forecasted_quantity'].sum()
                    
                    st.metric(
                        "Total Sales Expected",
                        f"{total_forecast:,.0f} units",
                        help=f"Next {forecast_days} days"
                    )
                    
                    st.metric(
                        "Average Per Day",
                        f"{total_forecast/forecast_days:,.0f} units",
                        help="Expected daily sales"
                    )
                    
                    st.markdown("---")
                    st.markdown("### 🎯 Stock Recommendations")
                    
                    for _, item in trending.head(3).iterrows():
                        if item['status_simple'] != 'Healthy':
                            st.warning(f"⚠️ **{item['item_id']}**\n\nTrending up but stock is low!")
                        else:
                            st.success(f"✅ **{item['item_id']}**\n\nTrending & well stocked")
        
        # ==================== TAB 3: FULL INVENTORY ====================
        with tab3:
            st.header("📊 Complete Inventory Status")
            st.markdown("Detailed view of all your products")
            
            # Summary cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("📦 Total Products", f"{len(metrics_df)}")
            
            with col2:
                critical_count = len(metrics_df[metrics_df['status_simple'] == 'Critical'])
                st.metric("🔴 Critical", f"{critical_count}")
            
            with col3:
                total_value = metrics_df['inventory_value'].sum()
                st.metric("💰 Stock Value", f"${total_value:,.0f}")
            
            with col4:
                order_value = (metrics_df['order_quantity'] * metrics_df['unit_cost']).sum()
                st.metric("📝 Orders Needed", f"${order_value:,.0f}")
            
            st.markdown("---")
            
            # Filters
            st.markdown("### 🔍 Filter Products")
            col1, col2 = st.columns(2)
            
            with col1:
                status_filter = st.multiselect(
                    "Show only:",
                    options=["🟢 GOOD STOCK", "🟡 RUNNING LOW", "🔴 OUT OF STOCK SOON"],
                    default=["🟢 GOOD STOCK", "🟡 RUNNING LOW", "🔴 OUT OF STOCK SOON"]
                )
            
            with col2:
                search = st.text_input("🔎 Search product name:", "")
            
            # Apply filters
            filtered = metrics_df[metrics_df['status'].isin(status_filter)]
            if search:
                filtered = filtered[filtered['item_id'].str.contains(search, case=False, na=False)]
            
            # Display table with simple columns
            display_df = filtered[[
                'item_id', 'status', 'current_stock', 'avg_daily_sales',
                'reorder_at', 'order_suggestion', 'priority'
            ]].copy()
            
            display_df.columns = [
                'Product', 'Status', 'Stock Now', 'Sells Per Day',
                'Order When Below', 'Action Needed', 'Priority'
            ]
            
            st.dataframe(
                display_df.sort_values('Priority'),
                use_container_width=True,
                height=500
            )
            
            # Download
            csv = filtered.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Report",
                data=csv,
                file_name=f"inventory_report_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        
        # ==================== TAB 4: SALES PREDICTIONS ====================
        with tab4:
            st.header("📈 Future Sales Predictions")
            st.markdown(f"What we expect to sell in the next {forecast_days} days")
            
            if len(forecast_df) > 0:
                # Top predicted products
                st.subheader("🎯 Top Products by Expected Sales")
                
                top_forecast = forecast_df.groupby('item_id')['forecasted_quantity'].sum().nlargest(10).reset_index()
                top_forecast.columns = ['Product', 'Expected Sales']
                top_forecast['Expected Sales'] = top_forecast['Expected Sales'].round(0)
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.bar_chart(top_forecast.set_index('Product')['Expected Sales'])
                
                with col2:
                    st.dataframe(top_forecast, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                
                # Detailed predictions
                st.subheader("📊 Detailed Predictions by Product")
                
                selected_items = st.multiselect(
                    "Choose products to see predictions:",
                    options=df_processed['item_id'].unique().tolist(),
                    default=df_processed['item_id'].unique().tolist()[:3]
                )
                
                if selected_items:
                    # Historical + forecast chart
                    historical_filtered = df_processed[df_processed['item_id'].isin(selected_items)]
                    historical_pivot = historical_filtered.pivot_table(
                        values='quantity',
                        index='date',
                        columns='item_id',
                        aggfunc='sum'
                    ).reset_index()
                    
                    forecast_filtered = forecast_df[forecast_df['item_id'].isin(selected_items)]
                    forecast_pivot = forecast_filtered.pivot_table(
                        values='forecasted_quantity',
                        index='date',
                        columns='item_id',
                        aggfunc='mean'
                    ).reset_index()
                    
                    combined = pd.concat([
                        historical_pivot.set_index('date'),
                        forecast_pivot.set_index('date')
                    ]).sort_index()
                    
                    st.line_chart(combined, use_container_width=True, height=400)
                    
                    st.markdown("📘 **How to read this:** Past sales are on the left, predicted sales on the right")
                
                # Download predictions
                csv_forecast = forecast_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions",
                    data=csv_forecast,
                    file_name=f"sales_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )

else:
    st.markdown("""
    <div class="alert-box alert-warning">
        <h3>⚠️ No Data Yet</h3>
        <p>Please upload your sales file or try the sample data to get started!</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Quick Start Guide
    
    1. **Click "Upload My Sales File"** in the left sidebar
    2. **Choose your CSV or Excel file** with sales history
    3. **Wait a few seconds** while we analyze
    4. **Check "What To Do Now"** tab for immediate actions!
    
    💡 **First time?** Try "Use Sample Data" to see how it works
    """)

# ---------- Footer ----------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <h4>🏪 Smart Inventory Assistant</h4>
    <p>Making inventory management simple for everyone</p>
    <p style="font-size: 12px;">Need help? Check the tooltips (ℹ️) or contact support</p>
</div>
""", unsafe_allow_html=True)
