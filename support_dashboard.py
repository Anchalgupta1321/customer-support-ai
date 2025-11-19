# support_dashboard_reordered.py
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np

# -------------------------------------
# 🧠 Page Configuration
# -------------------------------------
st.set_page_config(
    page_title="Dashly – Customer Support Insights",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Dashly – Customer Support Analytics Dashboard")
st.markdown("Gain insights into ticket trends, performance, and customer satisfaction — now with enhanced SLA metrics and distributions.")

# -------------------------------------
# 📂 Load Dataset (Safe)
# -------------------------------------
DATA_PATH = "customer_support_tickets_with_summary.csv"

@st.cache_data
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    
    # Normalize expected columns presence
    expected_cols = [
        "Ticket ID", "Date of Purchase", "First Response Time", "Time to Resolution",
        "Ticket Priority", "Ticket Channel", "Ticket Status", "Product Purchased",
        "Ticket Type", "Ticket Description", "summary", "Customer Satisfaction Rating",
        "Customer Email", "Customer Age", "Customer Gender", "Ticket Subject", "Agent Name"
    ]
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan  # create missing columns with NaN
    
    # Parse datetimes safely
    df["Date of Purchase"] = pd.to_datetime(df["Date of Purchase"], errors="coerce")
    df["First Response Time"] = pd.to_datetime(df["First Response Time"], errors="coerce")
    df["Time to Resolution"] = pd.to_datetime(df["Time to Resolution"], errors="coerce")
    
    # Compute relative hours (keep numeric durations meaningful)
    min_frt = df["First Response Time"].min(skipna=True)
    min_ttr = df["Time to Resolution"].min(skipna=True)
    earliest_time_series = pd.Series([min_frt, min_ttr]).dropna()
    if not earliest_time_series.empty:
        earliest_time = earliest_time_series.min().normalize()
        df["First Response Time (hrs)"] = (df["First Response Time"] - earliest_time).dt.total_seconds() / 3600
        df["Time to Resolution (hrs)"] = (df["Time to Resolution"] - earliest_time).dt.total_seconds() / 3600
    else:
        df["First Response Time (hrs)"] = np.nan
        df["Time to Resolution (hrs)"] = np.nan
    
    # Ensure numeric columns
    df["Customer Satisfaction Rating"] = pd.to_numeric(df["Customer Satisfaction Rating"], errors="coerce")
    df["Customer Age"] = pd.to_numeric(df["Customer Age"], errors="coerce")
    
    # Replace agent name missing
    df["Agent Name"] = df["Agent Name"].fillna("Unknown")
    
    # Keep rows with a valid purchase date
    df = df.dropna(subset=["Date of Purchase"])
    
    return df

df = load_data()

# -------------------------------------
# 🎛️ Sidebar Filters (Dependent Filtering)
# -------------------------------------
st.sidebar.header("🔍 Filters")

# Date range available
min_date = df["Date of Purchase"].min().date()
max_date = df["Date of Purchase"].max().date()
st.sidebar.markdown(f"**🗓 Available data:** {min_date} → {max_date}")

# Date input default values must be date objects
date_default = (min_date, max_date)
date_range = st.sidebar.date_input("📅 Select Date Range", value=list(date_default))

# Basic filters
# Use sorted unique lists (dropna)
def unique_vals(col):
    return sorted(df[col].dropna().unique().tolist())

selected_priority = st.sidebar.multiselect("🔥 Priority", unique_vals("Ticket Priority"), default=unique_vals("Ticket Priority"))
selected_channel = st.sidebar.multiselect("💬 Channel", unique_vals("Ticket Channel"), default=unique_vals("Ticket Channel"))
selected_status = st.sidebar.multiselect("✅ Status", unique_vals("Ticket Status"), default=unique_vals("Ticket Status"))

# Preliminary filter (non-dependent)
pre_filtered_df = df[
    (df["Ticket Priority"].isin(selected_priority)) &
    (df["Ticket Channel"].isin(selected_channel)) &
    (df["Ticket Status"].isin(selected_status)) &
    (df["Date of Purchase"].between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])))
].copy()

# Product master filter (dependent)
available_products = sorted(pre_filtered_df["Product Purchased"].dropna().unique().tolist())
if not available_products:
    available_products = ["Unknown"]
selected_product = st.sidebar.multiselect("💻 Product Purchased (Master Filter)", available_products, default=available_products)

df_after_product_filter = pre_filtered_df[pre_filtered_df["Product Purchased"].isin(selected_product)]

# Ticket Type dependent filter
available_ticket_types = sorted(df_after_product_filter["Ticket Type"].dropna().unique().tolist())
if not available_ticket_types:
    available_ticket_types = ["Unknown"]
selected_type = st.sidebar.multiselect("🎟 Ticket Type (Dependent Filter)", available_ticket_types, default=available_ticket_types)

filtered_df = df_after_product_filter[df_after_product_filter["Ticket Type"].isin(selected_type)].copy()

# Keyword search
search_text = st.sidebar.text_input("🔎 Search tickets (by keyword):")
if search_text:
    filtered_df = filtered_df[
        filtered_df["Ticket Description"].str.contains(search_text, case=False, na=False) |
        filtered_df["summary"].str.contains(search_text, case=False, na=False) |
        filtered_df["Ticket Subject"].str.contains(search_text, case=False, na=False)
    ]

# -------------------------------------
# KPI Calculation
# -------------------------------------
total_tickets = len(filtered_df)
resolved_tickets = filtered_df["Ticket Status"].fillna("").str.lower().eq("closed").sum()
backlog_tickets = total_tickets - resolved_tickets
high_priority_tickets = filtered_df["Ticket Priority"].isin(["Critical", "High"]).sum()
high_priority_percent = (high_priority_tickets / total_tickets * 100) if total_tickets else 0

# Repeat customer tickets (based on whole dataset)
repeat_emails = df["Customer Email"].value_counts()
repeat_emails_idx = repeat_emails[repeat_emails > 1].index.tolist()
repeat_customer_tickets = filtered_df[filtered_df["Customer Email"].isin(repeat_emails_idx)].shape[0]

# SLA breach (proxy)
sla_threshold_hrs = 8
hp_responded = filtered_df[filtered_df["Ticket Priority"].isin(["Critical", "High"])].dropna(subset=["First Response Time (hrs)"])
total_high_priority = len(hp_responded)
breached_sla = hp_responded[hp_responded["First Response Time (hrs)"] > sla_threshold_hrs].shape[0]
sla_breach_rate = (breached_sla / total_high_priority * 100) if total_high_priority else 0

# Detractor rate (CSAT=1)
total_rated_tickets = filtered_df["Customer Satisfaction Rating"].dropna().shape[0]
detractors = filtered_df[filtered_df["Customer Satisfaction Rating"] == 1].shape[0]
detractor_rate = (detractors / total_rated_tickets * 100) if total_rated_tickets else 0

avg_resolution_time = filtered_df["Time to Resolution (hrs)"].mean()
avg_response_time = filtered_df["First Response Time (hrs)"].mean()
avg_customer_age = filtered_df["Customer Age"].mean()

# -------------------------------------
# 🎯 Layout: Option A Sections (Premium Dashboard Style)
# -------------------------------------

# -------------------------
# 1) KPIs
# -------------------------
st.subheader("📌 Key Performance & SLA Metrics")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total Tickets", total_tickets)
k2.metric("Avg. Satisfaction", f"{filtered_df['Customer Satisfaction Rating'].mean():.2f}" if total_tickets else "N/A")
k3.metric("Resolution Rate", f"{(resolved_tickets/total_tickets*100):.1f}%" if total_tickets else "N/A")
k4.metric("Avg. Resolution Time", f"{avg_resolution_time:.1f} hrs" if not np.isnan(avg_resolution_time) else "N/A")
k5.metric("Avg. First Response", f"{avg_response_time:.1f} hrs" if not np.isnan(avg_response_time) else "N/A")
top_type = filtered_df["Ticket Type"].value_counts().idxmax() if not filtered_df.empty else "N/A"
top_count = filtered_df["Ticket Type"].value_counts().max() if not filtered_df.empty else 0
k6.metric("Most Frequent Type", top_type, f"{top_count} tickets")

st.markdown("---")
k7, k8, k9, k10, k11, k12 = st.columns(6)
k7.metric("💔 Detractor Rate (CSAT=1)", f"{detractor_rate:.1f}%")
k8.metric("⚠️ SLA Breach % (High Priority)", f"{sla_breach_rate:.1f}%")
k9.metric("🔥 High Priority %", f"{high_priority_percent:.1f}%")
k10.metric("📂 Backlog (Open/Pending)", f"{backlog_tickets}", delta=f"({(backlog_tickets/total_tickets*100):.1f}% of total)" if total_tickets else "")
k11.metric("🔄 Repeat Contact Tickets", f"{repeat_customer_tickets}")
k12.metric("Avg. Customer Age", f"{avg_customer_age:.1f}" if not np.isnan(avg_customer_age) else "N/A")

st.markdown("---")

# -------------------------
# 2) Ticket Overview
# -------------------------
st.header("🎯 Ticket Overview & Status Breakdown")
colA, colB = st.columns(2)

with colA:
    status_counts = filtered_df["Ticket Status"].fillna("Unknown").value_counts().reset_index()
    status_counts.columns = ["Ticket Status", "Count"]
    fig_status = px.bar(
        status_counts,
        x="Ticket Status",
        y="Count",
        color="Ticket Status",
        title="Tickets Count by Current Status",
        text_auto=True
    )
    st.plotly_chart(fig_status, use_container_width=True)

with colB:
    if filtered_df["Ticket Channel"].notna().any():
        fig2 = px.pie(filtered_df, names="Ticket Channel", title="Tickets by Channel", hole=0.4)
        fig2.update_traces(textinfo="percent+label")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No channel data to display.")

# Ticket type frequency (full width)
st.markdown("---")
ticket_type_counts = filtered_df["Ticket Type"].fillna("Unknown").value_counts().reset_index()
ticket_type_counts.columns = ["Ticket Type", "Count"]
fig_type_frequency = px.bar(
    ticket_type_counts,
    x="Ticket Type",
    y="Count",
    color="Count",
    color_continuous_scale="viridis",
    title="Ticket Frequency by Type",
    text_auto=True
)
st.plotly_chart(fig_type_frequency, use_container_width=True)

# -------------------------
# 3) Text Analytics (Word Clouds & Top Keywords)
# -------------------------
st.markdown("---")
st.header("📝 Text Analytics")

# Word Cloud - Ticket Descriptions + summary
st.subheader("☁️ Word Cloud — Common Phrases in Tickets")
text_data = ""
if filtered_df["Ticket Description"].notna().any():
    text_data += " ".join(filtered_df["Ticket Description"].dropna().astype(str))
if filtered_df["summary"].notna().any():
    text_data += " " + " ".join(filtered_df["summary"].dropna().astype(str))

if text_data.strip():
    stopwords = set(STOPWORDS)
    wc = WordCloud(background_color="white", width=1000, height=500, stopwords=stopwords, max_words=200, colormap="viridis").generate(text_data)
    fig_wc, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig_wc, use_container_width=True)
else:
    st.info("Not enough description/summary text to generate a word cloud for selected filters.")

# Word Cloud - Ticket Subject + Top Keywords
st.subheader("☁️ Word Cloud — Ticket Subjects & Top Keywords")
subject_text = " ".join(filtered_df["Ticket Subject"].dropna().astype(str))
if subject_text.strip():
    wc2 = WordCloud(width=1000, height=400, background_color="white", stopwords=STOPWORDS, colormap="plasma", max_words=150).generate(subject_text)
    fig_wc2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.imshow(wc2, interpolation="bilinear")
    ax2.axis("off")
    st.pyplot(fig_wc2, use_container_width=True)
else:
    st.info("No ticket subject text available for a word cloud.")

# Top keywords from subjects
st.subheader("🧱 Top Keywords from Ticket Subjects")
subject_words_series = filtered_df["Ticket Subject"].dropna().str.lower().str.replace(r"[^a-z0-9\s]", " ", regex=True).str.split()
all_words = [w for sublist in subject_words_series for w in sublist if w and w not in STOPWORDS]
top_n = 15
if all_words:
    word_freq = Counter(all_words).most_common(top_n)
    df_word_freq = pd.DataFrame(word_freq, columns=["Word", "Count"])
    fig_keywords = px.bar(df_word_freq, x="Word", y="Count", text_auto=True, title=f"Top {top_n} Most Frequent Words in Ticket Subjects", color="Count", color_continuous_scale="viridis")
    st.plotly_chart(fig_keywords, use_container_width=True)
else:
    st.info("No subject keywords to show.")

# -------------------------
# 4) Product Insights
# -------------------------
st.markdown("---")
st.header("📦 Product Insights")

# Tickets by Product (safe value_counts normalization)
st.subheader("📦 Tickets by Product Purchased")
if filtered_df["Product Purchased"].notna().any():
    prod_counts = filtered_df["Product Purchased"].value_counts().reset_index()
    # normalize column names safely
    cols = list(prod_counts.columns)
    prod_col = cols[0]
    count_col = cols[1]
    prod_counts = prod_counts.rename(columns={prod_col: "Product", count_col: "Count"})
    # Ensure unique column names
    prod_counts = prod_counts.loc[:, ~prod_counts.columns.duplicated()]
    fig_prod_volume = px.bar(prod_counts, x="Product", y="Count", color="Count", text_auto=True, title="Ticket Volume per Product", color_continuous_scale="viridis")
    st.plotly_chart(fig_prod_volume, use_container_width=True)
else:
    st.info("No product purchase data to show.")

# Average satisfaction by product
st.subheader("⭐ Average Satisfaction by Product")
if filtered_df["Product Purchased"].notna().any() and filtered_df["Customer Satisfaction Rating"].notna().any():
    prod_sat2 = filtered_df.groupby("Product Purchased")["Customer Satisfaction Rating"].mean().reset_index().rename(columns={"Customer Satisfaction Rating": "Avg Satisfaction"})
    prod_sat2 = prod_sat2.sort_values("Avg Satisfaction", ascending=False)
    fig_prod_sat2 = px.bar(prod_sat2, x="Product Purchased", y="Avg Satisfaction", color="Avg Satisfaction", text_auto=".2f", title="Average Satisfaction by Product", color_continuous_scale="RdYlGn")
    st.plotly_chart(fig_prod_sat2, use_container_width=True)
else:
    st.info("Not enough data to compute product satisfaction.")

# Product × Ticket Type heatmap (horizontal orientation)
st.subheader("🔥 Ticket Type × Product Heatmap")
try:
    heat_pivot = filtered_df.pivot_table(index="Product Purchased", columns="Ticket Type", values="Ticket ID", aggfunc="count", fill_value=0)
    # transpose for horizontal layout: Ticket Type on Y, Product on X
    heat_pivot_h = heat_pivot.T
    fig_prod_type_heat = px.imshow(
        heat_pivot_h,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Product Purchased", y="Ticket Type", color="Ticket Count"),
        title="Ticket Frequency: Ticket Type × Product (Horizontal)"
    )
    st.plotly_chart(fig_prod_type_heat, use_container_width=True)
except Exception as e:
    st.info("Unable to create Product × Ticket Type heatmap: " + str(e))

# Top 10 products by avg satisfaction (compact)
st.subheader("🏆 Top 10 Products by Avg. Satisfaction")
if "Product Purchased" in filtered_df.columns and filtered_df["Customer Satisfaction Rating"].notna().any():
    prod_sat = filtered_df.groupby("Product Purchased")["Customer Satisfaction Rating"].mean().reset_index().sort_values(by="Customer Satisfaction Rating", ascending=False).head(10)
    fig_prod_sat = px.bar(prod_sat, x="Product Purchased", y="Customer Satisfaction Rating", color="Customer Satisfaction Rating", text_auto=".2f", title="Top 10 Products by Avg. Satisfaction", color_continuous_scale="RdYlGn")
    st.plotly_chart(fig_prod_sat, use_container_width=True)
else:
    st.info("No product satisfaction data available.")

# -------------------------
# 5) Time Trends
# -------------------------
st.markdown("---")
st.header("📅 Ticket Trends Over Time")

# Weekly volume
if not filtered_df.empty:
    weekly = filtered_df.groupby(filtered_df["Date of Purchase"].dt.to_period("W")).size().reset_index(name="Count")
    weekly["Date of Purchase"] = weekly["Date of Purchase"].astype(str)
    fig_weekly = px.line(weekly, x="Date of Purchase", y="Count", markers=True, title="Weekly Ticket Volume", line_shape="spline")
    st.plotly_chart(fig_weekly, use_container_width=True)
else:
    st.info("No tickets in selected filters for time trends.")

# Operational load heatmap (Day x Hour)
st.subheader("⏳ Operational Load Analysis")
df_times = filtered_df.dropna(subset=["First Response Time"]).copy()
if not df_times.empty:
    df_times["Day of Week"] = df_times["First Response Time"].dt.day_name()
    df_times["Hour of Day"] = df_times["First Response Time"].dt.hour
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    df_times["Day of Week"] = pd.Categorical(df_times["Day of Week"], categories=day_order, ordered=True)
    load_heatmap_data = df_times.groupby(["Day of Week", "Hour of Day"]).size().unstack(fill_value=0)
    fig_load_heatmap = px.imshow(load_heatmap_data, x=load_heatmap_data.columns, y=load_heatmap_data.index, color_continuous_scale="Reds", labels=dict(x="Hour of Day (0-23)", y="Day of Week", color="Ticket Count"), title="Ticket Volume by Day and Hour (Based on First Response Time)", text_auto=True)
    st.plotly_chart(fig_load_heatmap, use_container_width=True)
else:
    st.info("Time-based operational analysis is not available for the selected filters.")

# -------------------------
# 6) Service Performance
# -------------------------
st.markdown("---")
st.header("⚙️ Service Level Performance & Distributions")
colC, colD = st.columns(2)

with colC:
    df_clean = filtered_df.dropna(subset=["Time to Resolution (hrs)"])
    if not df_clean.empty:
        q_low = df_clean["Time to Resolution (hrs)"].quantile(0.05)
        q_high = df_clean["Time to Resolution (hrs)"].quantile(0.95)
        df_clip = df_clean[(df_clean["Time to Resolution (hrs)"] > q_low) & (df_clean["Time to Resolution (hrs)"] < q_high)]
        fig_res_box = px.box(df_clip, x="Ticket Priority", y="Time to Resolution (hrs)", color="Ticket Priority", title="Time to Resolution Distribution by Priority (5th-95th Percentile)", points=False)
        st.plotly_chart(fig_res_box, use_container_width=True)
    else:
        st.info("Resolution time data is not available for the selected filters.")

with colD:
    if filtered_df["Ticket Channel"].notna().any():
        channel_perf = filtered_df.groupby("Ticket Channel").agg({"Customer Satisfaction Rating": "mean", "Ticket ID": "count"}).reset_index().rename(columns={"Ticket ID": "Total Tickets", "Customer Satisfaction Rating":"Avg Satisfaction"})
        fig_channel = px.bar(channel_perf, x="Ticket Channel", y="Total Tickets", color="Avg Satisfaction", color_continuous_scale="Viridis", text_auto=True, title="Tickets by Channel with Avg. Satisfaction")
        st.plotly_chart(fig_channel, use_container_width=True)
    else:
        st.info("No channel data to show performance.")

# -------------------------
# 7) Customer Demographics
# -------------------------
st.markdown("---")
st.header("👥 Customer Demographics")
colE, colF = st.columns(2)

with colE:
    if filtered_df["Customer Age"].notna().any():
        fig_age_hist = px.histogram(filtered_df.dropna(subset=["Customer Age"]), x="Customer Age", title="Customer Age Distribution", marginal="box", nbins=20)
        st.plotly_chart(fig_age_hist, use_container_width=True)
    else:
        st.info("No customer age data available.")

with colF:
    if filtered_df[["Customer Gender", "Ticket Type"]].dropna().shape[0] > 0:
        gender_type = filtered_df.groupby(["Customer Gender", "Ticket Type"]).size().reset_index(name="Count")
        fig_gender_bar = px.bar(gender_type, x="Ticket Type", y="Count", color="Customer Gender", barmode="group", title="Ticket Type by Customer Gender")
        st.plotly_chart(fig_gender_bar, use_container_width=True)
    else:
        st.info("Insufficient demographic breakdown data.")

# -------------------------
# 8) Satisfaction Correlation
# -------------------------
st.markdown("---")
st.header("😊 Satisfaction & Product Analysis")
colG, colH = st.columns(2)

with colG:
    heat_df = filtered_df.pivot_table(index="Ticket Type", columns="Ticket Priority", values="Customer Satisfaction Rating", aggfunc="mean")
    if not heat_df.empty:
        fig4 = px.imshow(heat_df, text_auto=".2f", color_continuous_scale="RdYlGn", title="Average Satisfaction by Type & Priority")
        st.plotly_chart(fig4, use_container_width=True)
    else:
        st.info("No satisfaction pivot available.")

with colH:
    # Top products already shown above, but keep a short summary table
    if filtered_df["Product Purchased"].notna().any() and filtered_df["Customer Satisfaction Rating"].notna().any():
        prod_summary = filtered_df.groupby("Product Purchased").agg(
            Avg_Satisfaction=("Customer Satisfaction Rating", "mean"),
            Total_Tickets=("Ticket ID", "count")
        ).reset_index().sort_values("Avg_Satisfaction", ascending=False).head(10)
        st.dataframe(prod_summary.style.format({"Avg_Satisfaction": "{:.2f}"}), use_container_width=True)
    else:
        st.info("No product satisfaction summary available.")

# -------------------------
# 9) Forecast
# -------------------------
st.markdown("---")
st.header("📈 Ticket Volume Projection")
if 'weekly' in locals() and not weekly.empty:
    forecast_df = weekly.copy()
    forecast_df["4-Week Moving Avg"] = forecast_df["Count"].rolling(window=4, min_periods=1).mean()
    fig7 = go.Figure()
    fig7.add_trace(go.Scatter(x=forecast_df["Date of Purchase"], y=forecast_df["Count"], mode="lines+markers", name="Actual Volume"))
    fig7.add_trace(go.Scatter(x=forecast_df["Date of Purchase"], y=forecast_df["4-Week Moving Avg"], mode="lines", name="4-Week Trend", line=dict(dash="dash")))
    fig7.update_layout(title="Weekly Ticket Volume Trend (4-Week Moving Average)", xaxis_title="Week of Purchase", yaxis_title="Tickets")
    st.plotly_chart(fig7, use_container_width=True)
else:
    st.info("No weekly data available for projection.")

# -------------------------------------
# 📥 Download Filtered Data
# -------------------------------------
st.sidebar.markdown("---")
csv = filtered_df.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(label="📥 Download Filtered Data", data=csv, file_name="filtered_tickets.csv", mime="text/csv")

# -------------------------------------
# 📞 Footer
# -------------------------------------
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit, Plotly & Pandas | Dashly AI Analytics © 2025")

