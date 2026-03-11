import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from dataset_generator import generate_dataset
from data_cleaning import clean_data
from model_training import train_model

from streamlit_option_menu import option_menu

st.set_page_config(page_title="Retail Analytics Platform",
                   layout="wide")

st.title("🏪 Retail Intelligence Analytics Platform")

st.markdown("AI-Driven Sales Analytics & Forecasting System")

# Sidebar Navigation

with st.sidebar:

    st.title("Navigation")

    selected = option_menu(
        "Dashboard Menu",
        ["Overview", "Sales Analytics", "Product Insights",
         "Regional Analysis", "Machine Learning Forecast"],
        icons=["house", "bar-chart", "box", "globe", "graph-up"],
        default_index=0
    )

    if st.button("Generate Dataset"):
        generate_dataset()

# Load data

df = pd.read_csv("dataset.csv")
df = clean_data("dataset.csv")

df["date"] = pd.to_datetime(df["date"])

model, actual, predicted = train_model(df)

df["revenue"] = df["price"] * df["quantity"]

# ================= OVERVIEW =================

if selected == "Overview":

    st.header("Business Overview")

    total_revenue = df["revenue"].sum()
    total_orders = len(df)
    avg_price = df["price"].mean()
    top_product = df.groupby("product")["quantity"].sum().idxmax()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Revenue", f"₹{int(total_revenue)}")
    col2.metric("Total Orders", total_orders)
    col3.metric("Average Price", f"₹{int(avg_price)}")
    col4.metric("Top Product", top_product)

    st.divider()

    col1, col2 = st.columns(2)

    sales_trend = df.groupby("date")["revenue"].sum().reset_index()

    fig1 = px.line(sales_trend,
                   x="date",
                   y="revenue",
                   title="Revenue Trend")

    col1.plotly_chart(fig1, width="stretch")
    fig2 = px.pie(df,
                  names="region",
                  values="revenue",
                  title="Revenue by Region")

    col2.plotly_chart(fig2, width="stretch")

# ================= SALES ANALYTICS =================

if selected == "Sales Analytics":

    st.header("Sales Performance Analytics")

    col1, col2 = st.columns(2)

    fig3 = px.bar(df,
                  x="product",
                  y="quantity",
                  title="Sales by Product")

    col1.plotly_chart(fig3, width="stretch")

    fig4 = px.scatter(df,
                      x="price",
                      y="quantity",
                      color="product",
                      title="Price vs Quantity Sold")

    col2.plotly_chart(fig4, width="stretch")

    fig5 = px.histogram(df,
                        x="price",
                        title="Price Distribution")

    st.plotly_chart(fig5, width="stretch")

    fig6 = px.box(df,
                  y="quantity",
                  title="Sales Quantity Distribution")

    st.plotly_chart(fig6, width="stretch")

# ================= PRODUCT INSIGHTS =================

if selected == "Product Insights":

    st.header("Product Performance Insights")

    product_sales = df.groupby("product")["revenue"].sum().reset_index()

    fig7 = px.bar(product_sales,
                  x="product",
                  y="revenue",
                  title="Revenue by Product")

    st.plotly_chart(fig7, width="stretch")

    fig8 = px.histogram(df,
                        x="product",
                        title="Product Frequency")

    st.plotly_chart(fig8, width="stretch")

    corr = df[["price","quantity","revenue"]].corr()

    fig9, ax = plt.subplots()
    sns.heatmap(corr,
                annot=True,
                cmap="coolwarm",
                ax=ax)

    st.pyplot(fig9)

# ================= REGIONAL ANALYSIS =================

if selected == "Regional Analysis":

    st.header("Regional Sales Insights")

    region_sales = df.groupby("region")["revenue"].sum().reset_index()

    fig10 = px.bar(region_sales,
                   x="region",
                   y="revenue",
                   title="Revenue by Region")

    st.plotly_chart(fig10, width="stretch")

    fig11 = px.box(df,
                   x="region",
                   y="quantity",
                   title="Region-wise Sales Distribution")

    st.plotly_chart(fig11, width="stretch")

    fig12 = px.pie(df,
                   names="region",
                   values="quantity",
                   title="Sales Share by Region")

    st.plotly_chart(fig12, width="stretch")

# ================= ML FORECAST =================

if selected == "Machine Learning Forecast":

    st.header("Sales Demand Forecast")

    pred_df = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    fig13 = px.line(pred_df,
                    title="Actual vs Predicted Sales")

    st.plotly_chart(fig13, width="stretch")

    fig14 = px.histogram(pred_df,
                         title="Prediction Distribution")

    st.plotly_chart(fig14, width="stretch")

    st.subheader("Test Prediction")

    price = st.slider("Price", 1000, 80000, 20000)
    day = st.slider("Day of Year", 1, 365, 150)

    import pandas as pd
    input_data = pd.DataFrame({
    "price": [price],
    "day": [day]
    })

    prediction = model.predict(input_data)

    st.success(f"Predicted Quantity Sold: {int(prediction[0])}")