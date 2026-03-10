
import os
import pandas as pd
import numpy as np



import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
# check folder
if not os.path.exists('outputs'):
    os.mkdir('outputs')
# ============================================================
# STEP 2: Load Dataset
# ============================================================
print("\n[1] Loading Dataset...")
df = pd.read_csv("C:/Users/SARVIN/Downloads/Mini-project -4/app_user_behavior_dataset.csv")
print(f"    Dataset Shape: {df.shape}")
print(f"    Columns: {list(df.columns)}")

# ============================================================
# STEP 3: Data Understanding
# ============================================================
print("\n[2] Data Understanding...")
print("\n--- Basic Statistics ---")
print(df.describe())
print("\n--- Data Types ---")
print(df.dtypes)
print("\n--- Missing Values ---")
print(df.isnull().sum())

# ============================================================
# STEP 4: Data Cleaning & Preprocessing
# ============================================================
print("\n[3] Data Cleaning & Preprocessing...")

# Handle missing values
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include='object').columns.tolist()

# Impute numeric with median
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Impute categorical with mode
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print(f"    Missing values after cleaning: {df.isnull().sum().sum()}")
print(f"    Numeric columns: {len(numeric_cols)}")
print(f"    Categorical columns: {len(categorical_cols)}")

# ============================================================
# STEP 5: EDA Visualizations
# ============================================================
print("\n[4] Exploratory Data Analysis...")

# Create the output directory if it doesn't exist
if not os.path.exists('outputs'):
    os.makedirs('outputs')

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("EDA - App User Behavior Dataset", fontsize=16, fontweight='bold')

axes[0,0].hist(df['engagement_score'], bins=40, color='#0D9488', edgecolor='white', alpha=0.85)
axes[0,0].set_title('Engagement Score Distribution')
axes[0,0].set_xlabel('Engagement Score')
axes[0,0].set_ylabel('Count')

axes[0,1].hist(df['churn_risk_score'], bins=40, color='#F96167', edgecolor='white', alpha=0.85)
axes[0,1].set_title('Churn Risk Score Distribution')
axes[0,1].set_xlabel('Churn Risk Score')

axes[0,2].hist(df['sessions_per_week'], bins=30, color='#6D2E46', edgecolor='white', alpha=0.85)
axes[0,2].set_title('Sessions Per Week')
axes[0,2].set_xlabel('Sessions Per Week')

sub_type = df['subscription_type'].value_counts()
axes[1,0].bar(sub_type.index, sub_type.values, color=['#0D9488','#14B8A6','#5EEAD4','#A7F3D0'])
axes[1,0].set_title('Subscription Type Distribution')
axes[1,0].set_xlabel('Subscription Type')
axes[1,0].set_ylabel('Count')

axes[1,1].scatter(df['sessions_per_week'], df['engagement_score'],
                  c=df['churn_risk_score'], cmap='RdYlGn_r', alpha=0.3, s=5)
axes[1,1].set_title('Sessions vs Engagement (colored by Churn Risk)')
axes[1,1].set_xlabel('Sessions Per Week')
axes[1,1].set_ylabel('Engagement Score')

corr_features = ['sessions_per_week','avg_session_duration_min','engagement_score','churn_risk_score','days_since_last_login']
corr = df[corr_features].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1,2], linewidths=0.5)
axes[1,2].set_title('Feature Correlation Heatmap')

plt.tight_layout()
plt.savefig("outputs/eda_plots.png", dpi=150, bbox_inches='tight')
plt.close()
print("    EDA plots saved → outputs/eda_plots.png")


# ============================================================
# STEP 6: Feature Selection & Scaling
# ============================================================
print("\n[5] Feature Selection & Scaling...")

features = [
    'sessions_per_week',
    'avg_session_duration_min',
    'daily_active_minutes',
    'feature_clicks_per_session',
    'notifications_opened_per_week',
    'in_app_search_count',
    'pages_viewed_per_session',
    'days_since_last_login',
    'content_downloads',
    'social_shares',
    'engagement_score',
    'churn_risk_score',
    'account_age_days'
]

X = df[features].copy()
print(f"    Selected {len(features)} features: {features}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"    Data scaled using StandardScaler")

# ============================================================
# STEP 7: Optimal Cluster - Elbow Method
# ============================================================
print("\n[6] Finding Optimal Clusters (Elbow Method)...")

inertia = []
sil_scores = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_, sample_size=5000, random_state=42))
    print(f"    K={k} | Inertia={km.inertia_:.0f} | Silhouette={sil_scores[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Optimal Cluster Selection", fontsize=14, fontweight='bold')

axes[0].plot(list(k_range), inertia, 'o-', color='#0D9488', linewidth=2, markersize=8)
axes[0].axvline(x=4, color='#F96167', linestyle='--', linewidth=1.5, label='Optimal K=4')
axes[0].set_title('Elbow Method (Inertia)')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(k_range), sil_scores, 's-', color='#6D2E46', linewidth=2, markersize=8)
axes[1].axvline(x=4, color='#F96167', linestyle='--', linewidth=1.5, label='Optimal K=4')
axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/elbow_silhouette.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Elbow & Silhouette plots saved → outputs/elbow_silhouette.png")


# ============================================================
# STEP 8: K-Means Clustering (K=4)
# ============================================================
print("\n[7] Training K-Means with K=4...")

OPTIMAL_K = 4
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

final_sil = silhouette_score(X_scaled, df['cluster'], sample_size=5000, random_state=42)
print(f"    Final Silhouette Score: {final_sil:.4f}")
print(f"    Cluster distribution:\n{df['cluster'].value_counts().sort_index()}")

# ============================================================
# STEP 9: PCA Visualization
# ============================================================
print("\n[8] PCA Dimensionality Reduction...")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"    Explained Variance Ratio: {pca.explained_variance_ratio_}")
print(f"    Total Variance Explained: {pca.explained_variance_ratio_.sum():.2%}")

colors = ['#0D9488','#F96167','#6D2E46','#F9A825']
cluster_names = {0: 'High Engagement', 1: 'Moderate Engagement', 2: 'Low/At-Risk', 3: 'Occasional Users'}

fig, ax = plt.subplots(figsize=(10, 7))
for c in range(OPTIMAL_K):
    mask = df['cluster'] == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=colors[c], label=f"Cluster {c}: {cluster_names[c]}",
               alpha=0.4, s=8, edgecolors='none')

ax.set_title('PCA Cluster Visualization (2D)', fontsize=14, fontweight='bold')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
ax.legend(markerscale=4, fontsize=11)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig("outputs/pca_clusters.png", dpi=150, bbox_inches='tight')
plt.close()
print("    PCA cluster plot saved → outputs/pca_clusters.png")


# ============================================================
# STEP 10: Cluster Profiling & Labeling
# ============================================================
print("\n[9] Cluster Profiling...")

profile_features = ['sessions_per_week','avg_session_duration_min','engagement_score',
                     'churn_risk_score','days_since_last_login','daily_active_minutes',
                     'content_downloads','social_shares']

cluster_profile = df.groupby('cluster')[profile_features].mean().round(2)
cluster_sizes = df['cluster'].value_counts().sort_index()

print("\n--- Cluster Profiles ---")
print(cluster_profile)

# Auto-label clusters based on engagement & churn
eng_rank = cluster_profile['engagement_score'].rank(ascending=False)
churn_rank = cluster_profile['churn_risk_score'].rank(ascending=True)

label_map = {}
for c in range(OPTIMAL_K):
    label_map[c] = cluster_names[c]

df['segment'] = df['cluster'].map(label_map)

print("\n--- Cluster Sizes ---")
for c in range(OPTIMAL_K):
    print(f"    Cluster {c} ({cluster_names[c]}): {cluster_sizes[c]:,} users")

# ============================================================
# STEP 11: Cluster Visualization - Radar / Bar Charts
# ============================================================
print("\n[10] Cluster Comparison Visualization...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Cluster Behavioral Profiles", fontsize=14, fontweight='bold')

# Bar chart - Engagement Score
bars = axes[0].bar([f"C{c}\n{cluster_names[c][:12]}" for c in range(OPTIMAL_K)],
                   cluster_profile['engagement_score'],
                   color=colors, edgecolor='white', linewidth=0.8)
axes[0].set_title('Avg Engagement Score by Cluster')
axes[0].set_ylabel('Engagement Score')
for bar, val in zip(bars, cluster_profile['engagement_score']):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}', ha='center', va='bottom', fontweight='bold')

# Bar chart - Churn Risk
bars2 = axes[1].bar([f"C{c}\n{cluster_names[c][:12]}" for c in range(OPTIMAL_K)],
                    cluster_profile['churn_risk_score'],
                    color=colors, edgecolor='white', linewidth=0.8)
axes[1].set_title('Avg Churn Risk Score by Cluster')
axes[1].set_ylabel('Churn Risk Score')
for bar, val in zip(bars2, cluster_profile['churn_risk_score']):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig("outputs/cluster_profiles.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Cluster profile chart saved → outputs/cluster_profiles.png")

# ============================================================
# STEP 12: Save Clustered Dataset & Profile
# ============================================================
print("\n[11] Saving Results...")

df.to_csv("outputs/clustered_users.csv", index=False)
cluster_profile['cluster_size'] = cluster_sizes
cluster_profile['segment_name'] = pd.Series(cluster_names)
cluster_profile.to_csv("outputs/cluster_profiles.csv")

print("    Clustered dataset → outputs/clustered_users.csv")
print("    Cluster profiles  → outputs/cluster_profiles.csv")

# ============================================================
# STEP 13: Business Insights Summary
# ============================================================
print("\n" + "=" * 65)
print("  BUSINESS INSIGHTS SUMMARY")
print("=" * 65)

for c in range(OPTIMAL_K):
    row = cluster_profile.loc[c]
    print(f"\n  Cluster {c} – {cluster_names[c]} ({int(row['cluster_size']):,} users)")
    print(f"    Engagement Score    : {row['engagement_score']:.2f}")
    print(f"    Churn Risk Score    : {row['churn_risk_score']:.4f}")
    print(f"    Sessions/Week       : {row['sessions_per_week']:.1f}")
    print(f"    Daily Active Mins   : {row['daily_active_minutes']:.1f}")
    print(f"    Days Since Login    : {row['days_since_last_login']:.1f}")

print("\n" + "=" * 65)
print("  APP_USER")
print(f"  Silhouette Score: {final_sil:.4f}")
print(f"  Total Users Segmented: {len(df):,}")
print("=" * 65)




import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')
import os

# ── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title="User Behavior Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #0D9488 0%, #065A82 100%);
        border-radius: 12px; padding: 20px; color: white;
        text-align: center; margin: 5px;
    }
    .metric-value { font-size: 2.2rem; font-weight: 800; }
    .metric-label { font-size: 0.85rem; opacity: 0.9; margin-top: 4px; }
    .cluster-card {
        background: #f8fafc; border-radius: 10px;
        padding: 16px; border-left: 5px solid;
        margin-bottom: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    .header-banner {
        background: linear-gradient(135deg, #0D9488, #065A82);
        padding: 28px 36px; border-radius: 14px;
        color: white; margin-bottom: 24px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] {
        background: #f0faf9; border-radius: 8px 8px 0 0;
        padding: 8px 20px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────
COLORS = ["#91A09F", '#F96167', '#6D2E46', '#F9A825']
CLUSTER_NAMES = {
    0: 'High Engagement',
    1: 'Moderate Engagement',
    2: 'Low / At-Risk',
    3: 'Occasional Users'
}
CLUSTER_ICONS = {0: '🏆', 1: '📊', 2: '⚠️', 3: '🌙'}
CLUSTER_ACTIONS = {
    0: 'Loyalty rewards, premium upsell, referral programs',
    1: 'Nudge campaigns, feature discovery, re-engagement',
    2: 'Retention offers, win-back emails, onboarding refresh',
    3: 'Personalized notifications, engagement challenges'
}
FEATURE_COLS = [
    'sessions_per_week', 'avg_session_duration_min', 'daily_active_minutes',
    'feature_clicks_per_session', 'notifications_opened_per_week', 'in_app_search_count',
    'pages_viewed_per_session', 'days_since_last_login', 'content_downloads',
    'social_shares', 'engagement_score', 'churn_risk_score', 'account_age_days'
]

# ── Data Loading & Model ─────────────────────────────────────
@st.cache_data(show_spinner="Loading & training model...")
def load_and_cluster(uploaded_path=None):
    if uploaded_path is not None:
        df = pd.read_csv(uploaded_path)
    else:
        df = pd.read_csv("app_user_behavior_dataset.csv")

    # Clean
    numeric = df.select_dtypes(include=np.number).columns
    cat_cols = df.select_dtypes(include='object').columns
    df[numeric] = df[numeric].fillna(df[numeric].median())
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode()[0])

    # Scale
    available = [f for f in FEATURE_COLS if f in df.columns]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[available])

    # KMeans
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    df['segment'] = df['cluster'].map(CLUSTER_NAMES)

    # Silhouette
    sil = silhouette_score(X_scaled, df['cluster'], sample_size=5000, random_state=42)

    # PCA
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    df['pca1'] = pca_coords[:, 0]
    df['pca2'] = pca_coords[:, 1]

    return df, kmeans, scaler, pca, sil, available

# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <h1 style="margin:0; font-size:2rem;">📊 App User Behavior Segmentation</h1>
    <p style="margin:6px 0 0; opacity:0.85;">Unsupervised Machine Learning 
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    
    

    uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])
    st.markdown("---")

    st.subheader("📌 Navigation")
    page = st.radio("Go to:", [
        "🏠 Overview",
        "📈 EDA",
        "🔍 Clustering",
        "🗺️ PCA Visualization",
        "👤 Cluster Profiles",
        "🔎 #User Lookup"
    ])

# ── Load Data ─────────────────────────────────────────────────
try:
    if uploaded:
        df, kmeans, scaler, pca, sil_score, feat_cols = load_and_cluster(uploaded)
    else:
        df, kmeans, scaler, pca, sil_score, feat_cols = load_and_cluster("app_user_behavior_dataset.csv")
    data_ready = True
except Exception as e:
    st.error(f"⚠️ Could not load dataset. Please upload your CSV file.\n\n`{e}`")
    data_ready = False

if not data_ready:
    st.stop()

cluster_profile = df.groupby('cluster')[feat_cols].mean().round(2)
cluster_sizes = df['cluster'].value_counts().sort_index()

# ── PAGE: OVERVIEW ───────────────────────────────────────────
if page == "🏠 Overview":
    st.subheader("📌 Project Overview")

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("50,000+", "Total Users"),
        ("4", "User Segments"),
        (f"{sil_score:.4f}", "Silhouette Score"),
        ("13", "Features Used")
    ]
    for col, (val, label) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🗂️ Cluster Summary")
    cols = st.columns(4)
    border_colors = ['#0D9488','#F96167','#6D2E46','#F9A825']
    for i, (c, col) in enumerate(zip(range(4), cols)):
        with col:
            name = CLUSTER_NAMES[c]
            size = cluster_sizes.get(c, 0)
            pct = size / len(df) * 100
            action = CLUSTER_ACTIONS[c]
            st.markdown(f"""
            <div class="cluster-card" style="border-left-color:{border_colors[i]}">
                <b>{CLUSTER_ICONS[c]} Cluster {c}</b><br>
                <span style="font-size:1.1rem; font-weight:700; color:{border_colors[i]}">{name}</span><br><br>
                <b>{size:,}</b> users ({pct:.1f}%)<br><br>
                <small>💡 {action}</small>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(100), use_container_width=True, height=300)

# ── PAGE: EDA ────────────────────────────────────────────────
elif page == "📈 EDA":
    st.subheader("📈 Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Distribution", "Relationships", "Categorical"])

    with tab1:
        col1, col2 = st.columns(2)
        num_cols = df.select_dtypes(include=np.number).columns.drop(['user_id','cluster','pca1','pca2'], errors='ignore').tolist()

        with col1:
            sel = st.selectbox("Select numeric column:", num_cols, index=num_cols.index('engagement_score') if 'engagement_score' in num_cols else 0)
        with col2:
            bins = st.slider("Bins:", 10, 80, 40)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(df[sel], bins=bins, color='#0D9488', edgecolor='white', alpha=0.85)
        ax.set_title(f'Distribution of {sel}', fontweight='bold')
        ax.set_xlabel(sel)
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.2)
        st.pyplot(fig)
        plt.close()

        st.markdown("**Descriptive Statistics**")
        st.dataframe(df[num_cols].describe().round(2), use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            x_col = st.selectbox("X Axis:", num_cols, index=0)
        with c2:
            y_col = st.selectbox("Y Axis:", num_cols, index=num_cols.index('engagement_score') if 'engagement_score' in num_cols else 1)

        fig, ax = plt.subplots(figsize=(8, 5))
        scatter = ax.scatter(df[x_col], df[y_col], c=df['cluster'],
                             cmap='tab10', alpha=0.3, s=5)
        ax.set_xlabel(x_col); ax.set_ylabel(y_col)
        ax.set_title(f'{x_col} vs {y_col} (colored by cluster)', fontweight='bold')
        plt.colorbar(scatter, ax=ax, label='Cluster')
        st.pyplot(fig)
        plt.close()

        st.markdown("**Correlation Heatmap**")
        fig2, ax2 = plt.subplots(figsize=(12, 8))
        corr_cols = [f for f in feat_cols if f in df.columns]
        sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax2,
                    linewidths=0.5, annot_kws={'size': 8})
        ax2.set_title('Feature Correlation Heatmap', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    with tab3:
        cat_feats = ['subscription_type', 'device_type', 'gender', 'country', 'marketing_source']
        cat_feats = [c for c in cat_feats if c in df.columns]
        sel_cat = st.selectbox("Select categorical column:", cat_feats)

        fig, ax = plt.subplots(figsize=(8, 4))
        vc = df[sel_cat].value_counts().head(10)
        ax.barh(vc.index, vc.values, color='#0D9488', edgecolor='white')
        ax.set_title(f'{sel_cat} Distribution', fontweight='bold')
        ax.set_xlabel('Count')
        st.pyplot(fig)
        plt.close()

# ── PAGE: CLUSTERING ─────────────────────────────────────────
elif page == "🔍 Clustering":
    st.subheader("🔍 K-Means Clustering Analysis")

    st.info("K-Means clustering was applied with **K=4** (selected via Elbow Method + Silhouette Score).")

    tab1, tab2 = st.tabs(["Elbow & Silhouette", "Cluster Distribution"])

    with tab1:
        with st.spinner("Computing elbow curve..."):
            inertia, sil_scores, k_range = [], [], range(2, 11)
            X = scaler.transform(df[feat_cols].fillna(0))
            for k in k_range:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(X)
                inertia.append(km.inertia_)
                sil_scores.append(silhouette_score(X, km.labels_, sample_size=3000, random_state=42))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(list(k_range), inertia, 'o-', color='#0D9488', linewidth=2, markersize=8)
        ax1.axvline(x=4, color='#F96167', linestyle='--', linewidth=1.8, label='Optimal K=4')
        ax1.set_title('Elbow Method', fontweight='bold')
        ax1.set_xlabel('Number of Clusters K'); ax1.set_ylabel('Inertia')
        ax1.legend(); ax1.grid(True, alpha=0.3)

        ax2.plot(list(k_range), sil_scores, 's-', color='#6D2E46', linewidth=2, markersize=8)
        ax2.axvline(x=4, color='#F96167', linestyle='--', linewidth=1.8, label='Optimal K=4')
        ax2.set_title('Silhouette Score', fontweight='bold')
        ax2.set_xlabel('Number of Clusters K'); ax2.set_ylabel('Silhouette Score')
        ax2.legend(); ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 5))
            sizes = [cluster_sizes.get(i, 0) for i in range(4)]
            labels = [f"{CLUSTER_ICONS[i]} {CLUSTER_NAMES[i]}\n{sizes[i]:,}" for i in range(4)]
            wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=COLORS,
                                               autopct='%1.1f%%', startangle=90,
                                               textprops={'fontsize': 9})
            ax.set_title('Cluster Size Distribution', fontweight='bold')
            st.pyplot(fig); plt.close()

        with col2:
            st.markdown("**Cluster Sizes**")
            for i in range(4):
                pct = cluster_sizes.get(i, 0) / len(df) * 100
                st.markdown(f"{CLUSTER_ICONS[i]} **Cluster {i} — {CLUSTER_NAMES[i]}**")
                st.progress(pct / 100)
                st.caption(f"{cluster_sizes.get(i,0):,} users ({pct:.1f}%)")

        st.metric("Final Silhouette Score", f"{sil_score:.4f}")

# ── PAGE: PCA ────────────────────────────────────────────────
elif page == "🗺️ PCA Visualization":
    st.subheader("🗺️ PCA 2D Cluster Visualization")

    var = pca.explained_variance_ratio_
    st.info(f"PCA reduced {len(feat_cols)} features to 2 components capturing **{var.sum():.1%}** of total variance.")

    sample_size = st.slider("Sample size for plot (faster rendering):", 1000, min(len(df), 15000), 5000)
    sample = df.sample(sample_size, random_state=42)

    fig, ax = plt.subplots(figsize=(10, 7))
    for c in range(4):
        mask = sample['cluster'] == c
        ax.scatter(sample.loc[mask, 'pca1'], sample.loc[mask, 'pca2'],
                   c=COLORS[c], label=f"{CLUSTER_ICONS[c]} {CLUSTER_NAMES[c]}",
                   alpha=0.5, s=12, edgecolors='none')

    ax.set_xlabel(f'PC1 ({var[0]:.1%} variance)', fontsize=11)
    ax.set_ylabel(f'PC2 ({var[1]:.1%} variance)', fontsize=11)
    ax.set_title('K-Means Clusters in PCA Space', fontsize=14, fontweight='bold')
    ax.legend(markerscale=3, fontsize=11)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("PC1 Variance", f"{var[0]:.2%}")
    with col2:
        st.metric("PC2 Variance", f"{var[1]:.2%}")

# ── PAGE: CLUSTER PROFILES ───────────────────────────────────
elif page == "👤 Cluster Profiles":
    st.subheader("👤 Cluster Behavioral Profiles")

    tabs = st.tabs([f"{CLUSTER_ICONS[i]} Cluster {i}" for i in range(4)])
    for i, tab in enumerate(tabs):
        with tab:
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(f"### {CLUSTER_ICONS[i]} {CLUSTER_NAMES[i]}")
                st.markdown(f"**Users:** {cluster_sizes.get(i,0):,} ({cluster_sizes.get(i,0)/len(df)*100:.1f}%)")
                st.markdown(f"**Business Action:** {CLUSTER_ACTIONS[i]}")
                st.markdown("---")
                row = cluster_profile.loc[i]
                display_metrics = {
                    'Engagement Score': ('engagement_score', '{:.1f}'),
                    'Churn Risk': ('churn_risk_score', '{:.3f}'),
                    'Sessions/Week': ('sessions_per_week', '{:.1f}'),
                    'Avg Session (min)': ('avg_session_duration_min', '{:.1f}'),
                    'Daily Active (min)': ('daily_active_minutes', '{:.1f}'),
                    'Days Since Login': ('days_since_last_login', '{:.1f}'),
                }
                for label, (col, fmt) in display_metrics.items():
                    if col in row.index:
                        st.metric(label, fmt.format(row[col]))

            with c2:
                # Radar/bar chart of key metrics
                profile_cols = [c for c in ['sessions_per_week','avg_session_duration_min',
                                             'engagement_score','content_downloads','social_shares'] if c in cluster_profile.columns]
                all_clusters_data = cluster_profile[profile_cols]
                normalized = (all_clusters_data - all_clusters_data.min()) / (all_clusters_data.max() - all_clusters_data.min() + 1e-9)

                fig, ax = plt.subplots(figsize=(6, 4))
                x = np.arange(len(profile_cols))
                for j in range(4):
                    alpha = 0.9 if j == i else 0.25
                    lw = 2.5 if j == i else 1
                    ax.plot(x, normalized.loc[j], 'o-', color=COLORS[j],
                            label=f"C{j}: {CLUSTER_NAMES[j][:12]}", alpha=alpha, linewidth=lw, markersize=6)

                ax.set_xticks(x)
                ax.set_xticklabels([c.replace('_', '\n') for c in profile_cols], fontsize=8)
                ax.set_title(f'Cluster {i} vs Others (Normalized)', fontweight='bold')
                ax.set_ylabel('Normalized Value')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig); plt.close()

    st.markdown("---")
    st.subheader("📊 Full Profile Comparison")
    st.dataframe(cluster_profile.style.background_gradient(cmap='YlOrRd', axis=0), use_container_width=True)

    # Downloadable clustered data
    #csv = df.to_csv(index=False).encode('utf-8')
    #st.download_button("⬇️ Download Clustered Dataset", csv, "clustered_users.csv", "text/csv")

# ── PAGE: USER LOOKUP ────────────────────────────────────────
elif page == "🔎 User Lookup":
    st.subheader("🔎 Individual User Segment Lookup")

    search_method = st.radio("Search by:", ["User ID", "Filter by Segment"])

    if search_method == "User ID":
        uid = st.number_input("Enter User ID:", min_value=int(df['user_id'].min()),
                               max_value=int(df['user_id'].max()), value=int(df['user_id'].iloc[0]))
        user_row = df[df['user_id'] == uid]
        if len(user_row) > 0:
            r = user_row.iloc[0]
            c = int(r['cluster'])
            st.success(f"{CLUSTER_ICONS[c]} User **{uid}** → **{CLUSTER_NAMES[c]}**")
            st.markdown(f"**Recommended Action:** {CLUSTER_ACTIONS[c]}")
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            col1.metric("Engagement Score", f"{r.get('engagement_score', 'N/A'):.1f}" if 'engagement_score' in r else "N/A")
            col2.metric("Churn Risk Score", f"{r.get('churn_risk_score', 'N/A'):.3f}" if 'churn_risk_score' in r else "N/A")
            col3.metric("Sessions/Week", f"{r.get('sessions_per_week', 'N/A')}" if 'sessions_per_week' in r else "N/A")
            st.markdown("**Full User Profile:**")
            st.dataframe(user_row.T, use_container_width=True)
        else:
            st.warning("User not found.")
    else:
        seg = st.selectbox("Select Segment:", [f"{CLUSTER_ICONS[i]} {CLUSTER_NAMES[i]}" for i in range(4)])
        c_idx = [i for i in range(4) if CLUSTER_NAMES[i] in seg][0]
        seg_df = df[df['cluster'] == c_idx][['user_id', 'segment'] + feat_cols].head(500)
        st.markdown(f"Showing top 500 users from **{CLUSTER_NAMES[c_idx]}** ({cluster_sizes.get(c_idx,0):,} total)")
        st.dataframe(seg_df, use_container_width=True)

        #csv = seg_df.to_csv(index=False).encode('utf-8')
        #st.download_button(f"⬇️ Download {CLUSTER_NAMES[c_idx]} Users", csv,
                           #f"cluster_{c_idx}_users.csv", "text/csv")



