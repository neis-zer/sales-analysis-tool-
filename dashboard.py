import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import io
from sklearn.linear_model import LinearRegression
import numpy as np

# Page config for wide layout and clean look
st.set_page_config(page_title="Advanced Sales Dashboard", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for professional light theme (white/blue/green accents, cards, shadows, rounded corners)
st.markdown("""
<style>
    /* Force Light Theme - Pure White & High Contrast */
    body, html {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }
    
    .stApp {
        background-color: #F5F7FA !important;
    }
    
    .main .block-container {
        padding-top: 2rem;
        background: #F5F7FA !important;
        min-height: 100vh;
    }
    
    /* Headings - Bold Black */
    h1, h2, h3, h4, h5, h6 {
        color: #000000 !important;
        font-weight: 700 !important;
        font-size: 1.5em !important;
    }
    
    /* All text - Dark & Readable */
    * {
        color: #333333 !important;
    }
    
    /* KPI Cards - Pure White, Strong Shadow, Large Bold Text */
    .metric-card {
        background: #FFFFFF !important;
        color: #000000 !important;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.15) !important;
        border: 2px solid #E5E7EB;
        margin: 1rem 0.5rem;
        text-align: center;
        transition: all 0.3s ease;
        font-size: 1.1rem;
        font-weight: 600;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(0,0,0,0.2) !important;
    }
    
    .metric-icon {
        font-size: 3rem !important;
        color: #059669 !important;
        margin-bottom: 1rem;
    }
    
    /* Sidebar - Light & Readable */
    section[data-testid="stSidebar"] {
        background: #F0F2F6 !important;
        color: #000000 !important;
        padding: 1.5rem !important;
    }
    
    section[data-testid="stSidebar"] label {
        color: #000000 !important;
        font-weight: 600;
    }
    
    /* Buttons - Bright Blue/White */
    .stButton > button {
        background: linear-gradient(45deg, #3B82F6, #1D4ED8) !important;
        color: white !important;
        border-radius: 12px;
        padding: 1rem 2rem;
        font-weight: 700 !important;
        font-size: 1.1rem;
        border: none;
        box-shadow: 0 8px 25px rgba(59,130,246,0.3);
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        background: linear-gradient(45deg, #2563EB, #1E40AF) !important;
        transform: translateY(-2px);
        box-shadow: 0 12px 30px rgba(59,130,246,0.4);
    }
    
    /* Dataframes/Charts - White Background */
    .element-container .dataframe {
        background: #FFFFFF !important;
        border-radius: 12px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.1);
        color: #000000 !important;
    }
    
    /* Plotly Charts - Force Light Theme */
    .modebar {
        background: #FFFFFF !important;
    }
    
    /* Warnings/Success - Good Contrast */
    div[role="alert"] {
        background: #FEF3C7 !important;
        color: #92400E !important;
        border: 1px solid #F59E0B;
    }
    
    .stSuccess {
        background: #D1FAE5 !important;
        color: #065F46 !important;
    }
    
    /* FIXED: Multiselect Dropdown Visibility - White BG + Black Text */
    div[data-baseweb="select"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #D1D5DB !important;
    }
    div[data-baseweb="select"] * {
        color: #000000 !important;
    }
    /* Dropdown listbox */
    ul[role="listbox"], [data-baseweb="listbox"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D1D5DB !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1) !important;
    }
    /* List items */
    li[role="option"], div[role="option"] {
        color: #000000 !important;
        background-color: transparent !important;
        padding: 8px 12px !important;
    }
    li[role="option"]:hover, div[role="option"]:hover {
        background-color: #E6F0FF !important;
        color: #000000 !important;
    }
    /* Selected items - visible tags */
    div[data-baseweb="tag"] {
        background-color: #3B82F6 !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
        padding: 4px 8px !important;
    }
    /* Sidebar multiselect specific */
    section[data-testid="stSidebar"] div[data-baseweb="select"] {
        background-color: #FFFFFF !important;
    }
</style>

""", unsafe_allow_html=True)

# Title
st.title("📊 Advanced Sales Analysis Dashboard")

@st.cache_data
def load_and_process_data():
    """Load sales_data.csv, process columns as per requirements."""
    df = pd.read_csv('sales_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])  # Convert Date to datetime
    df['Month'] = df['Date'].dt.strftime('%Y-%m')  # Create Month column
    df['Total'] = df['Quantity'] * df['Price']  # Total = Quantity * Price
    
    # Add sample Cost (70% of Price) and Profit since no Cost column exists
    df['Cost'] = df['Price'] * 0.7  # Sample cost margin
    df['Profit'] = df['Total'] - (df['Cost'] * df['Quantity'])  # Profit = Total - (Cost * Quantity)
    
    return df

df = load_and_process_data()

# 📍 Sidebar: Advanced Filters
st.sidebar.header("🔍 Advanced Filters")
# Multi-select Category
categories = st.sidebar.multiselect("Category", options=['All'] + sorted(df['Category'].unique().tolist()), default=['All'])
# Multi-select Product
products = st.sidebar.multiselect("Product", options=['All'] + sorted(df['Product'].unique().tolist()), default=['All'])
# Date range
date_range = st.sidebar.date_input("Date Range", value=(df['Date'].min(), df['Date'].max()))
min_date, max_date = date_range
# Price range slider
price_range = st.sidebar.slider(
    "Price Range",
    float(df['Price'].min()),
    float(df['Price'].max()),
    (float(df['Price'].min()), float(df['Price'].max())),
    step=1.0
)

# Apply filters
filtered_df = df[(df['Date'] >= pd.to_datetime(min_date)) & 
                 (df['Date'] <= pd.to_datetime(max_date)) & 
                 (df['Price'] >= price_range[0]) & 
                 (df['Price'] <= price_range[1])].copy()

if 'All' not in categories:
    filtered_df = filtered_df[filtered_df['Category'].isin(categories)]
if 'All' not in products:
    filtered_df = filtered_df[filtered_df['Product'].isin(products)]

# 📊 1. Dashboard Overview - KPI Metrics (st.columns, st.metric, emojis)
st.markdown('<h2 class="section-header">📊 Dashboard Overview</h2>', unsafe_allow_html=True)
if len(filtered_df) == 0:
    st.warning("No data matches the selected filters. Adjust filters to see metrics.")
else:
    col1, col2, col3, col4 = st.columns(4)
    
    total_sales = filtered_df['Total'].sum()
    total_profit = filtered_df['Profit'].sum()
    best_product = filtered_df.loc[filtered_df.groupby('Product')['Total'].idxmax(), 'Product'].iloc[0] if len(filtered_df) > 0 else 'N/A'
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">💰</div>
            <div><strong>Total Sales</strong></div>
        </div>
        """, unsafe_allow_html=True)
        st.metric("Total Sales", f"${total_sales:,.0f}", delta=None)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">💹</div>
            <div><strong>Total Profit</strong></div>
        </div>
        """, unsafe_allow_html=True)
        st.metric("Total Profit", f"${total_profit:,.0f}")
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">🏆</div>
            <div><strong>Best Product</strong></div>
        </div>
        """, unsafe_allow_html=True)
        st.metric("Best Product", best_product)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">📋</div>
            <div><strong>Total Records</strong></div>
        </div>
        """, unsafe_allow_html=True)
        st.metric("Records", len(filtered_df))

# 📦 2. Category Analysis
st.markdown('<h2 class="section-header">📦 Category Analysis</h2>', unsafe_allow_html=True)
col_a, col_b = st.columns(2)
with col_a:
    # Category-wise sales bar
    cat_sales = filtered_df.groupby('Category')['Total'].sum().reset_index()
    fig_bar = px.bar(cat_sales, x='Category', y='Total', 
                     title="Category-wise Sales",
                     color='Total', color_continuous_scale='blues')
    fig_bar.update_layout(template='plotly_white', height=400)
    st.plotly_chart(fig_bar, use_container_width=True)

with col_b:
    # Category distribution pie
    fig_pie = px.pie(filtered_df, values='Total', names='Category',
                     title="Category Distribution",
                     color_discrete_sequence=px.colors.sequential.Viridis)
    fig_pie.update_layout(template='plotly_white', height=400)
    st.plotly_chart(fig_pie, use_container_width=True)

# 📈 3. Sales Trends
st.markdown('<h2 class="section-header">📈 Sales Trends</h2>', unsafe_allow_html=True)
col_c, col_d = st.columns(2)

with col_c:
    # Monthly sales line
    monthly = filtered_df.groupby('Month')['Total'].sum().reset_index()
    fig_line = px.line(monthly, x='Month', y='Total',
                       title="Monthly Sales Trend",
                       markers=True, color_discrete_sequence=['#10b981'])
    fig_line.update_layout(template='plotly_white', height=400)
    st.plotly_chart(fig_line, use_container_width=True)

with col_d:
    # Top 5 products bar
    top5 = filtered_df.groupby('Product')['Total'].sum().nlargest(5).reset_index()
    fig_top5 = px.bar(top5, x='Product', y='Total',
                      title="Top 5 Products",
                      color='Total', color_continuous_scale='greens')
    fig_top5.update_layout(template='plotly_white', height=400)
    st.plotly_chart(fig_top5, use_container_width=True)

# 🎯 4. AI Sales Prediction
st.markdown('<h2 class="section-header">🔮 AI Sales Prediction (Next Month)</h2>', unsafe_allow_html=True)
if len(filtered_df) > 5:  # Need data for prediction
    monthly_sales = filtered_df.groupby('Month')['Total'].sum()
    months = np.arange(len(monthly_sales)).reshape(-1, 1)
    sales = monthly_sales.values.reshape(-1, 1)
    
    model = LinearRegression()
    model.fit(months, sales)
    
    next_month = len(months)
    pred_sales = model.predict([[next_month]])[0][0]
    
    st.success(f"**Predicted Sales for Next Month: ** 💰 **${pred_sales:,.0f}**")
    
    # Prediction line on trend chart
    future_months = np.arange(len(monthly_sales) + 1).reshape(-1, 1)
    pred_line = model.predict(future_months).flatten()
    fig_pred = px.line(x=monthly_sales.index, y=monthly_sales.values, 
                       title="Sales Trend with AI Prediction")
    fig_pred.add_scatter(x=monthly_sales.index.tolist() + [f"Pred_{next_month}"], 
                         y=np.concatenate([monthly_sales.values, [pred_sales]]),
                         mode='lines+markers', name='Prediction', line=dict(color='red', dash='dash'))
    fig_pred.update_layout(template='plotly_white', height=450)
    st.plotly_chart(fig_pred, use_container_width=True)
else:
    st.info("Need more monthly data for accurate prediction.")

# 💾 5. Download Filtered Data
st.markdown('<h2 class="section-header">💾 Export Data</h2>', unsafe_allow_html=True)
if len(filtered_df) > 0:
    csv_buffer = io.StringIO()
    filtered_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️ Download Filtered Dataset as CSV",
        data=csv_buffer.getvalue(),
        file_name="filtered_sales_data.csv",
        mime="text/csv"
    )
else:
    st.warning("No filtered data to download.")

# Footer
st.markdown("---")
st.markdown("*✨ Professional Sales Dashboard - Powered by Streamlit, Plotly & scikit-learn | All features implemented per requirements.*")

