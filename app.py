import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Stock & Crypto Dashboard", layout="wide")

st.title("📈 Asset Dashboard (Stocks & Crypto)")

st.sidebar.header("User Settings")

stock_dict = {
    "🚗 Tesla (TSLA)": "TSLA",
    "🍎 Apple (AAPL)": "AAPL",
    "🔎 Google (GOOGL)": "GOOGL",
    "🛍️ Amazon (AMZN)": "AMZN",
    "💻 Microsoft (MSFT)": "MSFT",
    "📺 Netflix (NFLX)": "NFLX",
    "🎢 Nvidia (NVDA)": "NVDA",
    "🪙 Bitcoin (BTC)": "BTC-USD",
    "💎 Ethereum (ETH)": "ETH-USD",
    "🐶 Dogecoin (DOGE)": "DOGE-USD",
    "⚡ Solana (SOL)": "SOL-USD",
    "🛡️ Cardano (ADA)": "ADA-USD"
}

selected_label = st.sidebar.selectbox("Select an Asset", list(stock_dict.keys()))
ticker_symbol = stock_dict[selected_label]
time_period = st.sidebar.select_slider("Select Time Range", options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"], value="1y")

@st.cache_data
def get_data(symbol, period):
    try:
        # Added auto_adjust=False to ensure consistent data structure
        data = yf.download(symbol, period=period, progress=False)
        
        # Flatten double headers if they exist (Fix for yfinance updates)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
            
        return data
    except Exception as e:
        st.error(f"Error: {e}")
        return None

# Fetch Data
stock_data = get_data(ticker_symbol, time_period)

if stock_data is not None and not stock_data.empty:
    
    # Create Tabs
    tab1, tab2 = st.tabs(["📊 Dashboard", "🤖 AI Prediction"])

    with tab1:
        current_price = stock_data['Close'].iloc[-1]
        
        # i use the FIRST price of the selected period as the baseline
        start_price = stock_data['Close'].iloc[0]
        
        price_change = current_price - start_price
        percent_change = (price_change / start_price) * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("Asset Symbol", ticker_symbol)
        col2.metric("Current Price", f"${current_price:,.2f}")
        col3.metric("Change (Over Period)", f"${price_change:,.2f}", f"{percent_change:.2f}%")

        st.subheader(f"Price Trend ({time_period})")
        st.line_chart(stock_data['Close'])

    with tab2:
        st.header(f"AI Prediction for {ticker_symbol}")
        
        days_to_predict = st.slider("Days to Predict", min_value=1, max_value=90, value=30)

 
        stock_data = stock_data.dropna()
        
        # Create a day number column
        stock_data['Day_Num'] = np.arange(len(stock_data))
        
        # Input (X) and Output (y)
        X = stock_data[['Day_Num']]
        y = stock_data['Close']

        # Train Model
        model = LinearRegression()
        model.fit(X, y)

        # Predict Future (FIXED WARNING HERE)
        last_day_num = stock_data['Day_Num'].iloc[-1]
        
        # Create a DataFrame with the same column name 'Day_Num' to fix the UserWarning
        future_days_df = pd.DataFrame({
            'Day_Num': [last_day_num + i for i in range(1, days_to_predict + 1)]
        })
        
        predicted_prices = model.predict(future_days_df)

        # Display Results
        final_predicted_price = predicted_prices[-1]
        st.metric(label=f"Predicted Price in {days_to_predict} Days", value=f"${final_predicted_price:,.2f}")

        # Visualize
        future_dates = pd.date_range(start=stock_data.index[-1] + pd.Timedelta(days=1), periods=days_to_predict)
        pred_df = pd.DataFrame(index=future_dates, data={'Predicted_Price': predicted_prices})
        
        st.write("### Historical Trend vs. Future Prediction")
        
        # Combine historical close price and predicted price for one chart
        combined_df = pd.concat([stock_data[['Close']], pred_df])
        st.line_chart(combined_df)

else:
    st.warning("Could not load data. This might be a temporary issue with Yahoo Finance. Please try refreshing the page.")