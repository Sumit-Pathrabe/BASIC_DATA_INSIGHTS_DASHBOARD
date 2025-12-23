import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(page_title="Data Analyzer", layout="wide")

st.title("🚀 Basic Data Science Dashboard")
st.markdown("Upload CSV and get instant analysis!")

# File uploader
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    # Read data
    df = pd.read_csv(uploaded_file)
    st.success(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Display data
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Data Preview")
        st.dataframe(df.head(), use_container_width=True)
    
    with col2:
        st.subheader("Dataset Info")
        st.metric("Rows", df.shape[0])
        st.metric("Columns", df.shape[1])
        st.json(df.dtypes.value_counts().to_dict())
    
    # Auto-generate charts
    st.subheader("📊 Quick Visualizations")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        col1, col2 = st.columns(2)
        
        with col1:
            if len(numeric_cols) > 0:
                fig = px.histogram(df, x=numeric_cols[0], title=f"Distribution of {numeric_cols[0]}")
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if len(numeric_cols) >= 2:
                fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1], 
                               title=f"{numeric_cols[0]} vs {numeric_cols[1]}")
                st.plotly_chart(fig, use_container_width=True)
    
    # Basic stats
    st.subheader("📈 Key Statistics")
    st.dataframe(df.describe(), use_container_width=True)
    
    # Correlation heatmap
    if len(numeric_cols) > 1:
        st.subheader("🔥 Correlation Matrix")
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, title="Feature Correlations", 
                       color_continuous_scale="RdBu_r")
        st.plotly_chart(fig, use_container_width=True)

else:
    st.info("👆 Upload a CSV file to get started! Works great with financial data, stock prices, or any tabular data.")
    
    # Sample data demo
    st.subheader("Demo with Sample Data")
    demo_data = pd.DataFrame({
        'Date': pd.date_range('2025-01-01', periods=10),
        'Stock_Price': np.random.randn(10).cumsum() + 100,
        'Volume': np.random.randint(1000, 10000, 10)
    })
    st.dataframe(demo_data)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ for data science projects | Perfect for financial analysis & ML demos.ML modelwouldbe integrated soon")
