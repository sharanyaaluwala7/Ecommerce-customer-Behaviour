from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_cleaning import REQUIRED_FILES, RAW, PROCESSED, run_pipeline, inspect_files
from src.analysis import calculate_kpis
from src.rfm_analysis import calculate_rfm

st.set_page_config(page_title="E-commerce Revenue Intelligence", page_icon="🛍️",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.main {background:#f7f9fc;}
[data-testid="stMetric"] {background:white;padding:16px;border-radius:12px;border:1px solid #e8edf4;}
.block-container {padding-top:1.5rem;}
</style>
""", unsafe_allow_html=True)
st.title("🛍️ E-commerce Customer Behaviour & Revenue Intelligence")
st.caption("Olist Brazilian marketplace | Business intelligence and customer analytics")

missing = [f for f in REQUIRED_FILES if not (RAW/f).exists()]
if missing:
    st.warning("The complete Olist dataset is not present yet. Add all required CSV files to `data/raw/`.")
    st.write("Currently available files:")
    status = inspect_files()
    st.dataframe(pd.DataFrame([{"file":k, **v} for k,v in status.items()]), use_container_width=True)
    st.error("Missing: " + ", ".join(missing))
    st.markdown("[Download the complete dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)")
    st.stop()

@st.cache_data(show_spinner="Preparing and validating Olist data...")
def load_data():
    tables, order_level, category_sales, quality = run_pipeline()
    rfm = calculate_rfm(order_level)
    return tables, order_level, category_sales, quality, rfm

try:
    tables, orders, category_sales, quality, rfm = load_data()
except Exception as exc:
    st.exception(exc)
    st.stop()

st.sidebar.header("Dashboard navigation")
page = st.sidebar.radio("Choose analysis", [
    "Executive Overview", "Customer Intelligence", "Product Intelligence",
    "Sales & Revenue", "Delivery & Satisfaction", "Data Quality"
])

# Common interactive filters
date_col = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce")
min_date, max_date = date_col.min().date(), date_col.max().date()
date_range = st.sidebar.date_input("Purchase date range", value=(min_date, max_date),
                                   min_value=min_date, max_value=max_date)
states = sorted(orders["customer_state"].dropna().unique().tolist())
selected_states = st.sidebar.multiselect("Customer state", states, default=[])
cats = sorted(category_sales["category"].dropna().unique().tolist())
selected_cats = st.sidebar.multiselect("Product category", cats, default=[])
segments = sorted(rfm["segment"].dropna().unique().tolist())
selected_segments = st.sidebar.multiselect("Customer segment", segments, default=[])

filtered = orders.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    dt = pd.to_datetime(filtered["order_purchase_timestamp"], errors="coerce")
    filtered = filtered[(dt.dt.date >= date_range[0]) & (dt.dt.date <= date_range[1])]
if selected_states:
    filtered = filtered[filtered["customer_state"].isin(selected_states)]
if selected_cats:
    category_order_ids = category_sales.loc[
        category_sales["category"].isin(selected_cats), "order_id"
    ].dropna().unique()
    filtered = filtered[filtered["order_id"].isin(category_order_ids)]
if selected_segments:
    segment_customers = rfm.loc[
        rfm["segment"].isin(selected_segments), "customer_unique_id"
    ].dropna().unique()
    filtered = filtered[filtered["customer_unique_id"].isin(segment_customers)]
filtered_rfm = rfm[rfm["customer_unique_id"].isin(
    filtered["customer_unique_id"].dropna().unique()
)]
filtered_order_ids = filtered["order_id"].dropna().unique()
kpis = calculate_kpis(filtered)

def money(x): return f"R$ {x:,.2f}"
def metric_row(values):
    cols = st.columns(len(values))
    for col, (label, value) in zip(cols, values):
        col.metric(label, value)

if page == "Executive Overview":
    st.subheader("Executive Overview")
    metric_row([
        ("Item revenue", money(kpis["total_revenue"])),
        ("Orders", f'{kpis["total_orders"]:,}'),
        ("Unique customers", f'{kpis["total_customers"]:,}'),
        ("Average order value", money(kpis["average_order_value"])),
    ])
    metric_row([
        ("Repeat customer rate", f'{kpis["repeat_customer_rate_pct"]:.1f}%'),
        ("On-time delivery", "N/A" if kpis["on_time_delivery_rate_pct"] is None else f'{kpis["on_time_delivery_rate_pct"]:.1f}%'),
        ("Average review", "N/A" if kpis["average_review_score"] is None else f'{kpis["average_review_score"]:.2f}/5'),
        ("Cancellation rate", f'{kpis["cancellation_rate_pct"]:.1f}%'),
    ])
    delivered = filtered[filtered["order_status"].eq("delivered")].copy()
    delivered["month"] = pd.to_datetime(delivered["order_purchase_timestamp"]).dt.to_period("M").astype(str)
    monthly = delivered.groupby("month", as_index=False)["item_revenue"].sum()
    c1,c2 = st.columns(2)
    c1.plotly_chart(px.line(monthly, x="month", y="item_revenue", markers=True,
                            title="Monthly item revenue"), use_container_width=True)
    catdata = category_sales[category_sales["order_status"].eq("delivered")]
    catdata = catdata[catdata["order_id"].isin(filtered_order_ids)]
    if selected_cats: catdata = catdata[catdata["category"].isin(selected_cats)]
    top = catdata.groupby("category", as_index=False)["price"].sum().nlargest(12,"price")
    c2.plotly_chart(px.bar(top, x="price", y="category", orientation="h",
                           title="Top categories by item revenue"), use_container_width=True)

elif page == "Customer Intelligence":
    st.subheader("Customer Intelligence")
    st.caption("RFM is calculated on delivered orders. Rule-based segments are descriptive and configurable.")
    metric_row([("Customers segmented", f"{len(filtered_rfm):,}"),
                ("Repeat customer rate", f'{kpis["repeat_customer_rate_pct"]:.1f}%')])
    seg = filtered_rfm["segment"].value_counts().rename_axis("segment").reset_index(name="customers")
    c1,c2 = st.columns(2)
    c1.plotly_chart(px.pie(seg, names="segment", values="customers", hole=.45,
                           title="Customer segments"), use_container_width=True)
    c2.plotly_chart(px.scatter(filtered_rfm, x="recency_days", y="monetary", color="segment",
                               size="frequency", hover_data=["customer_unique_id"],
                               title="RFM: recency vs monetary value"), use_container_width=True)
    st.dataframe(filtered_rfm.sort_values("monetary", ascending=False), use_container_width=True)

elif page == "Product Intelligence":
    st.subheader("Product Intelligence")
    d = category_sales[category_sales["order_status"].eq("delivered")].copy()
    d = d[d["order_id"].isin(filtered_order_ids)]
    if selected_cats: d = d[d["category"].isin(selected_cats)]
    bycat = d.groupby("category", as_index=False).agg(
        revenue=("price", "sum"), units_sold=("order_item_id", "count")
    )
    c1,c2 = st.columns(2)
    c1.plotly_chart(px.bar(bycat.nlargest(15,"revenue"), x="revenue", y="category",
                           orientation="h", title="Top categories by revenue"), use_container_width=True)
    c2.plotly_chart(px.bar(bycat.nlargest(15,"units_sold"), x="units_sold", y="category",
                           orientation="h", title="Top categories by units sold"), use_container_width=True)
    st.dataframe(bycat.sort_values("revenue",ascending=False), use_container_width=True)

elif page == "Sales & Revenue":
    st.subheader("Sales & Revenue")
    delivered = filtered[filtered["order_status"].eq("delivered")].copy()
    delivered["month"] = pd.to_datetime(delivered["order_purchase_timestamp"]).dt.to_period("M").astype(str)
    monthly = delivered.groupby("month", as_index=False)["item_revenue"].sum()
    st.plotly_chart(px.area(monthly, x="month", y="item_revenue", title="Monthly item revenue"),
                    use_container_width=True)
    p = tables["order_payments"].merge(tables["orders"][["order_id","customer_id"]], on="order_id", how="left")
    p = p[p["order_id"].isin(filtered_order_ids)]
    payment = p.groupby("payment_type",as_index=False)["payment_value"].sum()
    st.plotly_chart(px.bar(payment, x="payment_type", y="payment_value",
                           title="Payment value by payment type"), use_container_width=True)
    geo = filtered.groupby("customer_state",as_index=False)["item_revenue"].sum()
    st.plotly_chart(px.bar(geo.sort_values("item_revenue",ascending=False), x="customer_state",
                           y="item_revenue", title="Item revenue by customer state"),
                    use_container_width=True)

elif page == "Delivery & Satisfaction":
    st.subheader("Delivery & Customer Satisfaction")
    delivered = filtered[filtered["order_status"].eq("delivered")].copy()
    c1,c2 = st.columns(2)
    delivery = delivered.dropna(subset=["order_delivered_customer_date","order_estimated_delivery_date"])
    if len(delivery):
        delivery["delivery_group"] = (pd.to_datetime(delivery["order_delivered_customer_date"]) >
                                      pd.to_datetime(delivery["order_estimated_delivery_date"])).map({True:"Late",False:"On time"})
        c1.plotly_chart(px.histogram(delivery, x="delivery_group", color="delivery_group",
                                     title="Delivered orders: on time vs late"), use_container_width=True)
    review = delivered.dropna(subset=["review_score"])
    c2.plotly_chart(px.histogram(review, x="review_score", nbins=5,
                                 title="Review score distribution"), use_container_width=True)
    if len(delivery) and len(review):
        joined = delivery[["order_id","delivery_days","delivery_group"]].merge(
            review[["order_id","review_score"]],on="order_id",how="inner")
        st.plotly_chart(px.box(joined, x="delivery_group", y="review_score",
                               title="Review score by delivery performance"), use_container_width=True)
    st.metric("Average delivery days", "N/A" if kpis["average_delivery_days"] is None else f'{kpis["average_delivery_days"]:.1f}')

else:
    st.subheader("Data Quality & Coverage")
    st.dataframe(quality, use_container_width=True)
    st.download_button("Download data quality report", quality.to_csv(index=False),
                       "data_quality_report.csv", "text/csv")
    st.caption("Raw CSV files are preserved. Exact duplicate rows are removed by the pipeline and recorded in this report.")
