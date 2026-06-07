import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Customer Segmentation Pro", layout="wide")

# ---------------- CLEAN WHITE & LIGHT BLUE CSS ----------------
st.markdown(
    """
    <style>
    /* Main app background - soft off-white/light-blue tint */
    .stApp {
        background-color: #f4f7fc;
    }

    /* Clean typography with dark charcoal text for high contrast */
    h1, h2, h3, p, span, li {
        color: #1e293b !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    h1 {
        font-weight: 700 !important;
    }

    /* Premium Light Blue Containerized Cards for KPIs */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    }
    
    /* KPI Metric Values highlighted in a vibrant corporate blue */
    div[data-testid="stMetricValue"] {
        color: #0284c7 !important;
        font-weight: 700 !important;
    }
    
    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Sidebar Styling - Crisp White with light borders */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Global Card/Section Wrapper styling */
    .stDataFrame, div[data-testid="stExpander"] {
        background-color: #ffffff !important;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Set Matplotlib styles to match the clean corporate aesthetic
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "text.color": "#1e293b",
    "axes.labelcolor": "#475569",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "grid.color": "#e2e8f0"
})

# ---------------- TITLE ----------------
st.title("🛍️ Advanced Customer Segmentation Dashboard")
st.write("Target your ideal audience using real-time Machine Learning clustering models.")
st.markdown("---")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("Mall_Customers.csv")

# ---------------- EXTRA FEATURE: ADVANCED SIDEBAR FILTERS ----------------
st.sidebar.header("🎛️ Control Panel")

# 1. Dynamic Cluster Selection
num_clusters = st.sidebar.slider(
    "Number of Clusters (K)", 
    min_value=2, 
    max_value=8, 
    value=5,
    help="Select how many distinct customer groups you want the AI to look for."
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filter Data")

# 2. Gender Filter
gender = st.sidebar.multiselect(
    "Select Gender",
    df["Gender"].unique(),
    default=df["Gender"].unique()
)

# 3. Dynamic Age Range Filter
min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
age_range = st.sidebar.slider(
    "Age Range",
    min_value=min_age,
    max_value=max_age,
    value=(min_age, max_age)
)

# Apply filters
df = df[(df["Gender"].isin(gender)) & (df["Age"].between(age_range[0], age_range[1]))]

# ---------------- KPIs ----------------
st.subheader("📊 Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers Selected", len(df))
col2.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")
col3.metric("Avg Spending Score", f"{df['Spending Score (1-100)'].mean():.1f}/100")

st.markdown("---")

# ---------------- FEATURES ----------------
if len(df) >= num_clusters:
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    # ---------------- K-MEANS MODEL ----------------
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X)

    # ---------------- VISUALIZATIONS ----------------
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("🎯 Customer Segments")
        fig, ax = plt.subplots(figsize=(6, 4.2))
        
        # Plotting clusters with a clean modern palette
        scatter = ax.scatter(
            X.iloc[:, 0], X.iloc[:, 1], 
            c=df["Cluster"], 
            cmap="Set2", 
            s=75, 
            edgecolors='#ffffff', 
            alpha=0.9
        )
        
        # Plotting Centroids
        centroids = kmeans.cluster_centers_
        ax.scatter(centroids[:, 0], centroids[:, 1], c='black', s=150, marker='X', label='Centroids')
        
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        ax.legend()
        st.pyplot(fig)

    with col_chart2:
        st.subheader("👥 Age Distribution")
        fig2, ax2 = plt.subplots(figsize=(6, 4.2))
        ax2.hist(df["Age"], bins=12, color="#7dd3fc", edgecolor="#0284c7", alpha=0.85)
        ax2.set_xlabel("Age")
        ax2.set_ylabel("Count")
        st.pyplot(fig2)

    st.markdown("---")

    # ---------------- CLUSTER INSIGHTS ----------------
    st.subheader("📌 Cluster Insights")

    col_table, col_text = st.columns([2, 3])

    with col_table:
        cluster_info = df.groupby("Cluster")[["Annual Income (k$)", "Spending Score (1-100)", "Age"]].mean()
        st.dataframe(cluster_info, use_container_width=True)

    with col_text:
        st.markdown("""
        ### 🧠 Strategic Interpretation
        
        Depending on the number of clusters selected, your groups typically divide into:
        * 💎 **High Income + High Spending** $\\rightarrow$ High-value targets for premium features and luxury drops.
        * 🛍️ **Low Income + High Spending** $\\rightarrow$ Highly reactive to discount codes and clearance sales.
        * 💰 **High Income + Low Spending** $\\rightarrow$ Requires targeted re-engagement campaigns or loyalty incentives.
        * 📉 **Low Income + Low Spending** $\\rightarrow$ Budget-conscious consumers; minimal ad spend recommended.
        """)

else:
    st.warning("⚠️ Not enough data points remaining to generate the requested number of clusters. Please expand your sidebar filters.")

# ---------------- EXTRA FEATURE: EXPORT DATA & VIEW DATASET ----------------
st.markdown("---")
with st.expander("📂 View & Export Filtered Dataset"):
    col_btn, _ = st.columns([1, 4])
    
    # 4. CSV Downloader
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Segmented Data as CSV",
        data=csv,
        file_name='segmented_customer_data.csv',
        mime='text/csv',
    )
    st.dataframe(df, use_container_width=True)