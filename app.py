import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np
import time

from utils import load_assets, predict_all_airlines

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Smart Flight Price Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- LOAD ASSETS ---
try:
    model, ALL_AIRLINES = load_assets()
except Exception as e:
    st.error("⚠️ Model files not found. Please run `python train_model.py` first.")
    st.stop()

# --- HEADER ---
st.title("✈️ Smart Flight Price Predictor")
st.markdown("Enter your travel details below to predict and compare flight prices across multiple airlines.")
st.divider()

# --- SIDEBAR / INPUTS ---
st.sidebar.header("🛫 Flight Details")

with st.sidebar.form("prediction_form"):
    # Dates
    journey_date = st.date_input("Date of Journey", min_value=datetime.today())
    days_left = (journey_date - datetime.today().date()).days
    days_left = max(1, days_left) # Prevent 0 or negative days
    
    # Locations
    cities = ['Delhi', 'Mumbai', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai', 'Pune']
    source = st.selectbox("Source City", cities, index=0)
    destination = st.selectbox("Destination City", cities, index=1)
    
    # Flight Specs
    stops = st.selectbox("Stops", ['zero', 'one', 'two_or_more'])
    flight_class = st.selectbox("Class", ['Economy', 'Business'])
    duration = st.slider("Estimated Duration (Hours)", min_value=1.0, max_value=30.0, value=2.5, step=0.5)
    
    submit_button = st.form_submit_button(label="🔮 Predict Prices")

# --- MAIN LOGIC & OUTPUT ---
if submit_button:
    if source == destination:
        st.error("❌ Source and Destination cannot be the same city.")
    else:
        with st.spinner('Calculating prices across all airlines...'):
            time.sleep(0.5) # UX simulated delay for loading state
            
            # 1. Prepare Input
            user_input = {
                'source_city': source,
                'destination_city': destination,
                'stops': stops,
                'class': flight_class,
                'duration': duration,
                'days_left': days_left
            }
            
            # 2. Get Predictions
            results_df = predict_all_airlines(user_input, model, ALL_AIRLINES)
            
            # 3. Analytics Extraction
            cheapest_airline = results_df.iloc[0]['Airline']
            cheapest_price = results_df.iloc[0]['Predicted Price (₹)']
            avg_price = results_df['Predicted Price (₹)'].mean()
            savings = avg_price - cheapest_price

            # --- RENDER UI ---
            
            # Top Metrics / Recommendation Card
            st.subheader("🥇 Top Recommendation")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.info(f"**Cheapest Option:**\n### {cheapest_airline}")
            with col2:
                st.success(f"**Predicted Price:**\n### ₹{cheapest_price:,.2f}")
            with col3:
                st.metric(label="Compared to Market Average", 
                          value=f"₹{avg_price:,.2f}", 
                          delta=f"-₹{savings:,.2f} (Savings)", 
                          delta_color="normal")
            
            st.divider()

            # Data Layout: Table and Bar Chart
            st.subheader("📊 Price Breakdown & Visualizations")
            tab1, tab2, tab3 = st.tabs(["💰 Price Table", "📈 Bar Chart", "📉 Market Distribution"])
            
            with tab1:
                st.dataframe(
                    results_df.style.background_gradient(cmap='RdYlGn_r', subset=['Predicted Price (₹)']),
                    use_container_width=True,
                    hide_index=True
                )
            
            with tab2:
                # Color code cheapest as green, rest as red/orange
                colors = ['#2ca02c' if i == 0 else '#d62728' for i in range(len(results_df))]
                
                fig_bar = px.bar(
                    results_df, 
                    x='Airline', 
                    y='Predicted Price (₹)',
                    text_auto='.2s',
                    title=f"Predicted Prices: {source} to {destination}",
                    color='Airline',
                    color_discrete_sequence=colors
                )
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)
                
            with tab3:
                # Histogram to show distribution of predicted prices
                fig_hist = px.histogram(
                    results_df, 
                    x='Predicted Price (₹)', 
                    nbins=10,
                    title="Distribution of Predicted Market Prices",
                    marginal="box", # Adds a box plot on top
                    color_discrete_sequence=['#1f77b4']
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            # Bonus Insight: Trend Simulation
            st.divider()
            st.subheader("💡 Insights: When to Book?")
            
            # Simulate historical trend line for the cheapest airline
            simulated_days = list(range(1, 51))
            sim_prices = [cheapest_price + ((50 - day) * 30) + np.random.normal(0, 200) for day in simulated_days]
            
            trend_df = pd.DataFrame({
                'Days Left to Flight': simulated_days,
                'Estimated Price (₹)': sim_prices
            })
            
            fig_line = px.line(
                trend_df, 
                x='Days Left to Flight', 
                y='Estimated Price (₹)',
                title=f"Price Trend Simulation for {cheapest_airline}",
                markers=True
            )
            # Invert X axis so it reads 50 days left down to 1 day left
            fig_line.update_xaxes(autorange="reversed")
            st.plotly_chart(fig_line, use_container_width=True)