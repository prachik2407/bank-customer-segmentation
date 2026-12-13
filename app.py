import io
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from segmentation import FEATURES, create_sample_customers, prepare_data

st.set_page_config(page_title="Bank Customer Segmentation", page_icon="🏦", layout="wide")
st.title("🏦 Bank Customer Segmentation")
st.caption("Discover customer groups with unsupervised machine learning and plan more relevant campaigns.")

with st.sidebar:
    st.header("Project controls")
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    k = st.slider("Number of customer segments (K)", 2, 8, 4)
    st.markdown("**Required CSV columns**")
    for col in ["customer_id"] + FEATURES:
        st.code(col, language=None)
    st.caption("Demo data is synthetic. Do not upload confidential customer data to a public demo.")

if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        source = "Uploaded dataset"
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    raw = create_sample_customers()
    source = "Built-in synthetic demo dataset"

try:
    data = prepare_data(raw)
except Exception as exc:
    st.error(f"Dataset validation failed: {exc}")
    st.stop()

scaler = StandardScaler()
X = scaler.fit_transform(data[FEATURES])
model = KMeans(n_clusters=k, random_state=42, n_init=20)
data["cluster"] = model.fit_predict(X)
score = silhouette_score(X, data["cluster"])
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X)

profile = data.groupby("cluster")[FEATURES].mean().round(2)
profile.insert(0, "customers", data.groupby("cluster").size())
profile["share_%"] = (profile["customers"] / len(data) * 100).round(1)

def campaign(row):
    if row.account_balance >= profile.account_balance.median() and row.annual_income >= profile.annual_income.median():
        return "Premium banking and wealth-management education"
    if row.spending_score >= profile.spending_score.median() and row.transactions_per_month >= profile.transactions_per_month.median():
        return "Rewards, cashback and relevant card benefits"
    if row.account_balance >= profile.account_balance.median() and row.spending_score < profile.spending_score.median():
        return "Goal-based savings and fixed-deposit education"
    if row.age < 30:
        return "Starter account benefits and budgeting tools"
    return "Personalized account review based on customer needs"

campaigns = {int(i): campaign(row) for i, row in profile.iterrows()}
profile["suggested_campaign"] = [campaigns[int(i)] for i in profile.index]

a,b,c,d = st.columns(4)
a.metric("Customers analyzed", f"{len(data):,}")
b.metric("Segments created", str(k))
c.metric("Silhouette score", f"{score:.3f}")
d.metric("PCA variance retained", f"{pca.explained_variance_ratio_.sum()*100:.1f}%")
st.info(f"Data source: {source}. Clusters recalculate when the data or K changes.")

tab1,tab2,tab3,tab4 = st.tabs(["📊 Segment overview","🧭 PCA visualization","👥 Customer assignments","⬇️ Export"])
with tab1:
    st.subheader("Customer segment profiles")
    st.dataframe(profile, use_container_width=True)
    fig, ax = plt.subplots(figsize=(9,4))
    sns.countplot(data=data, x="cluster", color="#4C78A8", ax=ax)
    ax.set(title="Customers in each segment", xlabel="Segment", ylabel="Customers")
    st.pyplot(fig); plt.close(fig)
with tab2:
    st.subheader("PCA visualization")
    plot_df = pd.DataFrame({"PC1":coords[:,0],"PC2":coords[:,1],"Segment":data.cluster.astype(str)})
    fig, ax = plt.subplots(figsize=(9,5))
    sns.scatterplot(data=plot_df,x="PC1",y="PC2",hue="Segment",palette="tab10",alpha=.75,s=45,ax=ax)
    ax.set_title("Customer segments projected into two dimensions")
    st.pyplot(fig); plt.close(fig)
    st.caption("PCA visualizes the six-dimensional feature space. K-Means uses the original scaled features.")
with tab3:
    st.subheader("Customer-level assignments")
    st.dataframe(data, use_container_width=True, height=420)
    selected = st.selectbox("Inspect a segment", sorted(data.cluster.unique()))
    st.write("**Suggested campaign:** " + campaigns[int(selected)])
    st.dataframe(data[data.cluster == selected].head(20), use_container_width=True)
with tab4:
    st.subheader("Download results and trained model")
    st.download_button("Download customer assignments CSV", data.to_csv(index=False).encode(), "segmented_customers.csv", "text/csv")
    st.download_button("Download segment profile CSV", profile.to_csv().encode(), "segment_profile.csv", "text/csv")
    bundle = {"scaler":scaler,"kmeans":model,"pca":pca,"features":FEATURES,"cluster_campaigns":campaigns}
    buf = io.BytesIO(); joblib.dump(bundle, buf)
    st.download_button("Download trained model", buf.getvalue(), "customer_segmentation_model.joblib", "application/octet-stream")

with st.expander("About this project and limitations"):
    st.markdown("""
    - K-Means groups customers by similarity across selected numeric features.
    - StandardScaler prevents large-unit features from dominating distance calculations.
    - PCA projects the standardized feature space into two components for visualization.
    - Silhouette score measures cluster separation; it is not a conversion metric.
    - Campaign suggestions are illustrative rules, not predictions of purchase behaviour.
    - Included data is synthetic, not real bank customer information.
    - Protect customer privacy, assess fairness, and validate campaigns before real use.
    """)
st.markdown("---")
st.caption("Python • Streamlit • Scikit-learn • K-Means • PCA")
