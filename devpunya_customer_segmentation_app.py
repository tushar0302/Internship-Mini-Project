# ==========================================================
# Devpunya Customer Segmentation Dashboard
# Developed by: Tushar Joshi
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------- Page Setup ---------------------------
st.set_page_config(page_title="Devpunya Customer Segmentation", layout="centered")

# -------------------- App Header ---------------------------
st.title("🔮 Devpunya Customer Segmentation Dashboard")
st.markdown("""
This dashboard analyzes customer behavior using **Machine Learning (K-Means Clustering)**  
to help Devpunya Enterprise Pvt. Ltd. understand different customer groups.
""")

# -------------------- Load Dataset -------------------------
try:
    df = pd.read_csv("customer_segments.csv")
    st.success("✅ Using local dataset: customer_segments.csv")
except FileNotFoundError:
    st.warning("⚠️ Local dataset not found! Using sample data instead.")
    df = pd.DataFrame({
        'Customer_ID': range(1, 101),
        'Bookings_per_Year': np.random.randint(1, 20, 100),
        'Average_Spending': np.random.randint(500, 5000, 100),
        'Satisfaction_Rating': np.random.randint(1, 6, 100)
    })

# -------------------- Show Data Preview --------------------
st.subheader("📊 Customer Data Preview")
st.write(df.head())

# -------------------- Data Preprocessing -------------------
try:
    features = df[['Bookings_per_Year', 'Average_Spending', 'Satisfaction_Rating']]
except KeyError:
    st.error("❌ Required columns not found in dataset! Please include 'Bookings_per_Year', 'Average_Spending', 'Satisfaction_Rating'.")
    st.stop()

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# -------------------- K-Means Model ------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_features)

# -------------------- Cluster Summary ----------------------
st.subheader("🧠 Cluster Summary")
cluster_summary = df.groupby('Cluster')[['Bookings_per_Year', 'Average_Spending', 'Satisfaction_Rating']].mean()
st.dataframe(cluster_summary.style.highlight_max(axis=0, color='lightgreen'))

# -------------------- Visualization ------------------------
st.subheader("📈 Cluster Visualization")
fig, ax = plt.subplots(figsize=(8,6))
scatter = ax.scatter(
    df['Bookings_per_Year'],
    df['Average_Spending'],
    c=df['Cluster'],
    cmap='viridis',
    s=100,
    alpha=0.8,
    edgecolors='k'
)
plt.title("Customer Segmentation for Devpunya’s Spiritual Services")
plt.xlabel("Bookings per Year")
plt.ylabel("Average Spending (₹)")
st.pyplot(fig)

# -------------------- Insights -----------------------------
st.subheader("💡 Insights")
st.markdown("""
- **Cluster 0:** Frequent, high-spending customers — loyal and active users.  
- **Cluster 1:** Festival-only or occasional customers.  
- **Cluster 2:** New or low-engagement customers.  

**Business Use:**  
Devpunya can use these insights for **targeted marketing**,  
**personalized offers**, and **retention strategies**.
""")

# -------------------- Download Section ---------------------
csv = df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Download Segmented Data (CSV)",
    data=csv,
    file_name="Devpunya_Segmentation_Output.csv",
    mime="text/csv"
)

st.success("✅ Clustering Completed Successfully!")
