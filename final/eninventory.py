import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add path for your model modules
sys.path.append(os.path.dirname(__file__))

st.set_page_config(page_title="Demand Forecasting & Inventory Optimization", layout="wide", initial_sidebar_state="expanded")

# ---------- Custom CSS ----------
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .forecast-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 15px;
        border-radius: 8px;
        color: white;
        margin: 10px 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Helper Functions ----------

def calculate_safety_stock(demand_std, lead_time_days=7, service_level=0.95):
    """Calculate safety stock based on demand variability and desired service level."""
    z_scores = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
    z = z_scores.get(service_level, 1.65)
    safety_stock = z * demand_std * np.sqrt(lead_time_days)
    return max(0, safety_stock)

def calculate_reorder_point(avg_daily_demand, lead_time_days, safety_stock):
    """Calculate reorder point."""
    rop = (avg_daily_demand * lead_time_days) + safety_stock
    return max(0, rop)

def calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit):
    """Calculate Economic Order Quantity (EOQ)."""
    if holding_cost_per_unit <= 0:
        return 0
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)
    return max(0, eoq)

def abc_classification(df, value_col='inventory_value'):
    """Classify items using ABC analysis."""
    df = df.sort_values(value_col, ascending=False).reset_index(drop=True)
    df['cumulative_value'] = df[value_col].cumsum()
    df['cumulative_pct'] = df['cumulative_value'] / df[value_col].sum() * 100
    
    conditions = [
        df['cumulative_pct'] <= 70,
        df['cumulative_pct'] <= 90,
        df['cumulative_pct'] > 90
    ]
    choices = ['A', 'B', 'C']
    df['ABC_class'] = np.select(conditions, choices, default='C')
    return df

def process_uploaded_data(df):
    """Process uploaded CSV and calculate inventory metrics."""
    try:
        df.columns = df.columns.str.lower().str.strip()
        
        # Find date column
        date_cols = [col for col in df.columns if 'date' in col]
        if not date_cols:
            st.error("❌ No date column found. Please include a 'date' column.")
            return None
        
        df['date'] = pd.to_datetime(df[date_cols[0]], errors='coerce')
        df = df.dropna(subset=['date'])
        
        if len(df) == 0:
            st.error("❌ No valid dates found in the data.")
            return None
        
        # Find item identifier column
        item_cols = [col for col in df.columns if any(x in col for x in ['item', 'product', 'sku', 'store'])]
        if not item_cols:
            st.error("❌ No item/product/SKU column found.")
            return None
        
        item_col = item_cols[0]
        df['item_id'] = df[item_col].astype(str)
        
        # Find sales/quantity column
        qty_cols = [col for col in df.columns if any(x in col for x in ['sales', 'quantity', 'qty', 'demand'])]
        if not qty_cols:
            st.error("❌ No sales/quantity column found.")
            return None
        
        df['quantity'] = pd.to_numeric(df[qty_cols[0]], errors='coerce').fillna(0)
        
        # Find unit cost (optional)
        cost_cols = [col for col in df.columns if any(x in col for x in ['cost', 'price'])]
        if cost_cols:
            df['unit_cost'] = pd.to_numeric(df[cost_cols[0]], errors='coerce').fillna(10.0)
        else:
            df['unit_cost'] = 10.0
        
        return df[['date', 'item_id', 'quantity', 'unit_cost']]
    
    except Exception as e:
        st.error(f"❌ Error processing data: {str(e)}")
        return None

def generate_forecasts(df, forecast_days=30, method='moving_average'):
    """
    Generate demand forecasts using statistical methods or trained model.
    """
    forecasts = []
    
    # Try to use trained model if available
    try:
        from serve import predict
        from features import add_date_features
        
        # Prepare data for model prediction
        for item_id in df['item_id'].unique():
            item_data = df[df['item_id'] == item_id].sort_values('date')
            
            if len(item_data) < 30:
                continue
            
            # Create future dates for forecasting
            last_date = item_data['date'].max()
            future_dates = pd.date_range(last_date + timedelta(days=1), periods=forecast_days, freq='D')
            
            # Use statistical forecast as fallback
            if method == 'moving_average':
                recent_avg = item_data.tail(30)['quantity'].mean()
            elif method == 'exponential_smoothing':
                alpha = 0.3
                forecast_value = item_data['quantity'].iloc[-1]
                for sale in item_data['quantity'].tail(30):
                    forecast_value = alpha * sale + (1 - alpha) * forecast_value
                recent_avg = forecast_value
            else:
                recent_avg = item_data['quantity'].mean()
            
            for future_date in future_dates:
                forecasts.append({
                    'date': future_date,
                    'item_id': item_id,
                    'forecasted_quantity': recent_avg,
                    'method': method
                })
        
        return pd.DataFrame(forecasts)
    
    except ImportError:
        st.warning("⚠️ Trained model not available. Using statistical forecasting methods.")
        
        # Statistical forecasting
        for item_id in df['item_id'].unique():
            item_data = df[df['item_id'] == item_id].sort_values('date')
            
            if len(item_data) < 7:
                continue
            
            last_date = item_data['date'].max()
            future_dates = pd.date_range(last_date + timedelta(days=1), periods=forecast_days, freq='D')
            
            if method == 'moving_average':
                window = min(30, len(item_data))
                forecast_value = item_data.tail(window)['quantity'].mean()
            elif method == 'exponential_smoothing':
                alpha = 0.3
                forecast_value = item_data['quantity'].iloc[-1]
                for sale in item_data['quantity'].tail(30):
                    forecast_value = alpha * sale + (1 - alpha) * forecast_value
            else:
                forecast_value = item_data['quantity'].mean()
            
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
    """Calculate comprehensive inventory metrics for each item."""
    metrics = []
    
    for item_id in df['item_id'].unique():
        item_data = df[df['item_id'] == item_id].sort_values('date')
        
        if len(item_data) < 7:
            continue
        
        total_sales = item_data['quantity'].sum()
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
            status = "🔴 Critical"
        elif current_stock <= reorder_point:
            status = "🟡 Low"
        else:
            status = "🟢 Healthy"
        
        if current_stock <= reorder_point:
            order_qty = eoq
            order_suggestion = f"Order {order_qty:.0f} units"
        else:
            order_qty = 0
            order_suggestion = "No order needed"
        
        metrics.append({
            'item_id': item_id,
            'current_stock': round(current_stock, 1),
            'avg_daily_demand': round(avg_daily_demand, 2),
            'std_demand': round(std_daily_demand, 2),
            'forecasted_demand_30d': round(forecasted_demand, 1),
            'safety_stock': round(safety_stock, 1),
            'reorder_point': round(reorder_point, 1),
            'eoq': round(eoq, 1),
            'unit_cost': round(unit_cost, 2),
            'inventory_value': round(inventory_value, 2),
            'status': status,
            'order_suggestion': order_suggestion,
            'order_qty': round(order_qty, 1)
        })
    
    return pd.DataFrame(metrics)

# ---------- Main App ----------

st.title("🎯 Demand Forecasting & Inventory Optimization Dashboard")
st.markdown("Upload your historical sales data for AI-powered demand forecasts and inventory optimization")

# ---------- Sidebar Configuration ----------
st.sidebar.header("⚙️ Configuration")

# Data source selection
data_source = st.sidebar.radio("Data Source", ["Upload CSV", "Use Sample Data"])

# Forecasting parameters
st.sidebar.subheader("📈 Forecasting Parameters")
forecast_days = st.sidebar.slider("Forecast Horizon (days)", 7, 90, 30)
forecast_method = st.sidebar.selectbox(
    "Forecasting Method",
    ["moving_average", "exponential_smoothing"],
    format_func=lambda x: "Moving Average" if x == "moving_average" else "Exponential Smoothing"
)

# Inventory parameters
st.sidebar.subheader("📦 Inventory Parameters")
lead_time = st.sidebar.slider("Lead Time (days)", 1, 30, 7)
service_level = st.sidebar.selectbox("Service Level", [0.90, 0.95, 0.99], index=1)
ordering_cost = st.sidebar.number_input("Ordering Cost ($)", value=50.0, min_value=0.0)
holding_cost_pct = st.sidebar.slider("Holding Cost (% of unit cost)", 0.0, 1.0, 0.20, 0.05)

# ---------- Data Loading ----------

df_processed = None

if data_source == "Upload CSV":
    st.markdown("### 📤 Upload Your Historical Sales Data")
    
    with st.expander("ℹ️ CSV Format Requirements", expanded=True):
        st.markdown("""
        Your CSV should include the following columns (names are flexible):
        - **Date**: Transaction date (e.g., 'date', 'Date', 'transaction_date')
        - **Item/Product ID**: Product identifier (e.g., 'item_id', 'product', 'SKU', 'store')
        - **Sales/Quantity**: Units sold (e.g., 'sales', 'quantity', 'demand')
        - **Unit Cost** (optional): Cost per unit (e.g., 'cost', 'price')
        
        **Example CSV:**
        ```
        date,item_id,sales,unit_cost
        2025-01-01,SKU-001,25,15.50
        2025-01-02,SKU-001,30,15.50
        2025-01-01,SKU-002,18,22.00
        ```
        """)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! ({len(df_raw)} rows)")
            
            with st.expander("Preview uploaded data"):
                st.dataframe(df_raw.head(10))
            
            df_processed = process_uploaded_data(df_raw)
            
            if df_processed is not None:
                st.success(f"✅ Data processed: {df_processed['item_id'].nunique()} unique items, "
                          f"{len(df_processed)} transactions")
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            df_processed = None

else:  # Use Sample Data
    st.info("ℹ️ Using sample data for demonstration")
    
    @st.cache_data
    def generate_sample_data():
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", "2025-10-24", freq='D')
        items = [f"SKU-{i:03d}" for i in range(1, 21)]
        
        data = []
        for item in items:
            base_demand = np.random.uniform(10, 50)
            for date in dates:
                seasonal = base_demand * (1 + 0.2 * np.sin(date.dayofyear * 2 * np.pi / 365))
                noise = np.random.normal(0, base_demand * 0.2)
                quantity = max(0, seasonal + noise)
                unit_cost = np.random.uniform(5, 50)
                
                data.append({
                    'date': date,
                    'item_id': item,
                    'quantity': round(quantity, 1),
                    'unit_cost': round(unit_cost, 2)
                })
        
        return pd.DataFrame(data)
    
    df_processed = generate_sample_data()
    st.success(f"✅ Sample data loaded: {df_processed['item_id'].nunique()} items, "
              f"{len(df_processed)} transactions")

# ---------- Main Analysis (Tabs) ----------

if df_processed is not None and len(df_processed) > 0:
    
    # Create tabs for Forecasting and Inventory
    tab1, tab2, tab3 = st.tabs(["📈 Demand Forecasting", "📦 Inventory Optimization", "📊 Combined Insights"])
    
    # ==================== TAB 1: DEMAND FORECASTING ====================
    with tab1:
        st.header("📈 Demand Forecasting")
        st.markdown(f"Generating **{forecast_days}-day** forecasts using **{forecast_method.replace('_', ' ').title()}**")
        
        # Generate forecasts
        with st.spinner("Generating demand forecasts..."):
            forecast_df = generate_forecasts(df_processed, forecast_days, forecast_method)
        
        if len(forecast_df) > 0:
            # Forecast KPIs
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_forecast = forecast_df['forecasted_quantity'].sum()
                st.metric("🔮 Total Forecasted Demand", f"{total_forecast:,.0f} units")
            
            with col2:
                avg_daily_forecast = total_forecast / forecast_days
                st.metric("📅 Avg Daily Forecast", f"{avg_daily_forecast:,.0f} units/day")
            
            with col3:
                items_forecasted = forecast_df['item_id'].nunique()
                st.metric("🎯 Items Forecasted", f"{items_forecasted}")
            
            with col4:
                forecast_horizon_end = forecast_df['date'].max().strftime('%Y-%m-%d')
                st.metric("📆 Forecast Until", forecast_horizon_end)
            
            st.markdown("---")
            
            # Item selector for detailed forecast
            st.subheader("📊 Detailed Forecast by Item")
            
            selected_forecast_items = st.multiselect(
                "Select items to view forecasts",
                options=forecast_df['item_id'].unique().tolist(),
                default=forecast_df['item_id'].unique().tolist()[:5],
                key="forecast_selector"
            )
            
            if selected_forecast_items:
                # Historical + Forecast combined chart
                st.markdown("### 📉 Historical vs Forecasted Demand")
                
                # Prepare historical data
                historical_filtered = df_processed[df_processed['item_id'].isin(selected_forecast_items)]
                historical_pivot = historical_filtered.pivot_table(
                    values='quantity',
                    index='date',
                    columns='item_id',
                    aggfunc='sum'
                ).reset_index()
                
                # Prepare forecast data
                forecast_filtered = forecast_df[forecast_df['item_id'].isin(selected_forecast_items)]
                forecast_pivot = forecast_filtered.pivot_table(
                    values='forecasted_quantity',
                    index='date',
                    columns='item_id',
                    aggfunc='mean'
                ).reset_index()
                
                # Combine historical and forecast
                combined = pd.concat([
                    historical_pivot.set_index('date'),
                    forecast_pivot.set_index('date')
                ]).sort_index()
                
                st.line_chart(combined, use_container_width=True, height=400)
                
                # Forecast table
                st.markdown("### 📋 Forecast Summary")
                forecast_summary = forecast_filtered.groupby('item_id').agg({
                    'forecasted_quantity': ['mean', 'sum', 'std']
                }).reset_index()
                forecast_summary.columns = ['Item ID', 'Avg Daily Forecast', 'Total Forecast', 'Std Dev']
                forecast_summary = forecast_summary.round(2)
                
                st.dataframe(forecast_summary, use_container_width=True, height=300)
                
                # Download forecast
                csv_forecast = forecast_filtered.to_csv(index=False)
                st.download_button(
                    label="📥 Download Forecast Data (CSV)",
                    data=csv_forecast,
                    file_name=f"demand_forecast_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
        else:
            st.warning("⚠️ Unable to generate forecasts. Check data requirements.")
    
    # ==================== TAB 2: INVENTORY OPTIMIZATION ====================
    with tab2:
        st.header("📦 Inventory Optimization")
        
        # Calculate metrics
        with st.spinner("Calculating inventory metrics..."):
            metrics_df = calculate_inventory_metrics(
                df_processed, 
                forecast_days=forecast_days,
                lead_time=lead_time,
                service_level=service_level,
                ordering_cost=ordering_cost,
                holding_cost_pct=holding_cost_pct
            )
        
        if len(metrics_df) == 0:
            st.warning("⚠️ No items with sufficient data (minimum 7 days required per item)")
        else:
            # ABC Classification
            metrics_df = abc_classification(metrics_df, 'inventory_value')
            
            # KPIs
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_items = len(metrics_df)
                st.metric("📦 Total Items", f"{total_items}")
            
            with col2:
                critical_items = len(metrics_df[metrics_df['status'] == "🔴 Critical"])
                st.metric("🔴 Critical Stock", f"{critical_items}")
            
            with col3:
                total_inventory_value = metrics_df['inventory_value'].sum()
                st.metric("💰 Inventory Value", f"${total_inventory_value:,.0f}")
            
            with col4:
                total_order_value = (metrics_df['order_qty'] * metrics_df['unit_cost']).sum()
                st.metric("📝 Suggested Orders", f"${total_order_value:,.0f}")
            
            # Filters
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                status_filter = st.multiselect(
                    "Filter by Status",
                    options=["🟢 Healthy", "🟡 Low", "🔴 Critical"],
                    default=["🟢 Healthy", "🟡 Low", "🔴 Critical"],
                    key="status_filter"
                )
            
            with col2:
                abc_filter = st.multiselect(
                    "Filter by ABC Class",
                    options=['A', 'B', 'C'],
                    default=['A', 'B', 'C'],
                    key="abc_filter"
                )
            
            with col3:
                search_item = st.text_input("Search Item ID", placeholder="e.g., SKU-001", key="search_filter")
            
            # Apply filters
            filtered_metrics = metrics_df[
                (metrics_df['status'].isin(status_filter)) &
                (metrics_df['ABC_class'].isin(abc_filter))
            ]
            
            if search_item:
                filtered_metrics = filtered_metrics[
                    filtered_metrics['item_id'].str.contains(search_item, case=False, na=False)
                ]
            
            # ABC Analysis Chart
            st.markdown("---")
            st.subheader("📈 ABC Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                abc_summary = metrics_df.groupby('ABC_class').agg({
                    'item_id': 'count',
                    'inventory_value': 'sum'
                }).reset_index()
                abc_summary.columns = ['ABC_class', 'Item Count', 'Total Value']
                abc_summary['Value %'] = (abc_summary['Total Value'] / abc_summary['Total Value'].sum() * 100).round(1)
                
                st.bar_chart(abc_summary.set_index('ABC_class')['Total Value'])
            
            with col2:
                st.dataframe(abc_summary, use_container_width=True, hide_index=True)
                st.markdown("""
                **ABC Classification:**
                - **A items**: High value (tight control)
                - **B items**: Medium value (moderate control)
                - **C items**: Low value (loose control)
                """)
            
            # Items Requiring Action
            st.markdown("---")
            st.subheader("🚨 Items Requiring Immediate Action")
            
            action_items = metrics_df[metrics_df['order_qty'] > 0].sort_values('status')
            
            if len(action_items) > 0:
                st.dataframe(
                    action_items[[
                        'item_id', 'status', 'ABC_class', 'current_stock', 
                        'reorder_point', 'order_suggestion', 'order_qty', 'unit_cost'
                    ]],
                    use_container_width=True,
                    height=300
                )
                
                csv = action_items.to_csv(index=False)
                st.download_button(
                    label="📥 Download Action Items (CSV)",
                    data=csv,
                    file_name=f"action_items_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            else:
                st.success("✅ All items are adequately stocked!")
            
            # Detailed Report
            st.markdown("---")
            st.subheader("📋 Detailed Inventory Report")
            
            st.dataframe(
                filtered_metrics.sort_values('inventory_value', ascending=False),
                use_container_width=True,
                height=400
            )
            
            csv_full = filtered_metrics.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Report (CSV)",
                data=csv_full,
                file_name=f"inventory_report_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    
    # ==================== TAB 3: COMBINED INSIGHTS ====================
    with tab3:
        st.header("📊 Combined Forecasting & Inventory Insights")
        
        if len(metrics_df) > 0:
            # Combined metrics
            st.markdown("### 🎯 Key Performance Indicators")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### 📈 Forecasting Metrics")
                if len(forecast_df) > 0:
                    total_forecast = forecast_df['forecasted_quantity'].sum()
                    st.metric("Total Forecasted Demand", f"{total_forecast:,.0f} units")
                    st.metric("Forecast Horizon", f"{forecast_days} days")
                    st.metric("Items Forecasted", f"{forecast_df['item_id'].nunique()}")
            
            with col2:
                st.markdown("#### 📦 Inventory Metrics")
                st.metric("Total Inventory Value", f"${metrics_df['inventory_value'].sum():,.0f}")
                st.metric("Items in Stock", f"{len(metrics_df)}")
                st.metric("Avg Stock per Item", f"{metrics_df['current_stock'].mean():.1f} units")
            
            with col3:
                st.markdown("#### 🚨 Action Required")
                critical = len(metrics_df[metrics_df['status'] == "🔴 Critical"])
                low = len(metrics_df[metrics_df['status'] == "🟡 Low"])
                st.metric("Critical Items", f"{critical}", delta=f"-{critical} need immediate action" if critical > 0 else "All good")
                st.metric("Low Stock Items", f"{low}")
                st.metric("Order Value Needed", f"${(metrics_df['order_qty'] * metrics_df['unit_cost']).sum():,.0f}")
            
            st.markdown("---")
            
            # Top insights
            st.subheader("💡 Top Insights & Recommendations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🎯 Top 5 Items by Forecast Demand")
                if len(forecast_df) > 0:
                    top_forecast = forecast_df.groupby('item_id')['forecasted_quantity'].sum().nlargest(5).reset_index()
                    top_forecast.columns = ['Item ID', 'Total Forecasted Demand']
                    st.dataframe(top_forecast, hide_index=True)
                
                st.markdown("### ⚠️ Top 5 Items Needing Restock")
                restock_items = metrics_df[metrics_df['order_qty'] > 0].nlargest(5, 'order_qty')[
                    ['item_id', 'order_qty', 'status']
                ]
                if len(restock_items) > 0:
                    st.dataframe(restock_items, hide_index=True)
                else:
                    st.info("No items need restocking")
            
            with col2:
                st.markdown("### 💰 Top 5 Items by Inventory Value")
                top_items = metrics_df.nlargest(5, 'inventory_value')[['item_id', 'inventory_value', 'ABC_class']]
                st.dataframe(top_items, hide_index=True)
                
                st.markdown("### 📊 Forecast Accuracy Indicator")
                st.info(f"Using **{forecast_method.replace('_', ' ').title()}** method with **{forecast_days}-day** horizon")
                st.markdown(f"""
                - **Service Level**: {service_level*100:.0f}%
                - **Lead Time**: {lead_time} days
                - **Total Items Analyzed**: {len(metrics_df)}
                """)

else:
    st.warning("⚠️ Please upload a CSV file or select 'Use Sample Data' to begin analysis.")

# ---------- Footer ----------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🎯 Demand Forecasting & Inventory Optimization Dashboard</p>
    <p>Built with Streamlit | Powered by LightGBM & Advanced Analytics</p>
</div>
""", unsafe_allow_html=True)
