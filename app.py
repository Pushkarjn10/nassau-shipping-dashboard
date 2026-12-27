from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Nassau Candy Logistics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- TITLE & DESCRIPTION ---
st.title("Nassau Candy Factory-to-Customer Shipping Route Efficiency")
st.markdown("""
This interactive dashboard provides route-level operational intelligence for Nassau Candy Distributor.
Identify efficient pathways, detect bottlenecks, compare shipping modes, and drill down to individual customer transactions.
""")

# --- DATA LOADING AND PREPROCESSING ---
@st.cache_data
def load_data():
    # CSV file must sit in the same folder as app.py
    data_path = Path(__file__).parent / "Nassau Candy Distributor.csv"
    df = pd.read_csv(data_path)

    # 1. Product to Factory Map Definition
    product_factory_data = [
        ("Chocolate", "Wonka Bar - Nutty Crunch Surprise", "Lot's O' Nuts"),
        ("Chocolate", "Wonka Bar - Fudge Mallows", "Lot's O' Nuts"),
        ("Chocolate", "Wonka Bar -Scrumdiddlyumptious", "Lot's O' Nuts"),
        ("Chocolate", "Wonka Bar - Milk Chocolate", "Wicked Choccy's"),
        ("Chocolate", "Wonka Bar - Triple Dazzle Caramel", "Wicked Choccy's"),
        ("Sugar", "Laffy Taffy", "Sugar Shack"),
        ("Sugar", "SweeTARTS", "Sugar Shack"),
        ("Sugar", "Nerds", "Sugar Shack"),
        ("Sugar", "Fun Dip", "Sugar Shack"),
        ("Other", "Fizzy Lifting Drinks", "Sugar Shack"),
        ("Sugar", "Everlasting Gobstopper", "Secret Factory"),
        ("Sugar", "Hair Toffee", "The Other Factory"),
        ("Other", "Lickable Wallpaper", "Secret Factory"),
        ("Other", "Wonka Gum", "Secret Factory"),
        ("Other", "Kazookles", "The Other Factory")
    ]
    df_prod_fact = pd.DataFrame(product_factory_data, columns=["Division", "Product Name", "Factory"])

    factory_coords_data = [
        ("Lot's O' Nuts", 32.881893, -111.768036),
        ("Wicked Choccy's", 32.076176, -81.088371),
        ("Sugar Shack", 48.119140, -96.181150),
        ("Secret Factory", 41.446333, -90.565487),
        ("The Other Factory", 35.117500, -89.971107)
    ]
    df_fact_coords = pd.DataFrame(factory_coords_data, columns=["Factory", "Factory Latitude", "Factory Longitude"])
    df_factory_full = pd.merge(df_prod_fact, df_fact_coords, on="Factory", how="left")

    df["Product Name"] = df["Product Name"].str.strip()
    df_factory_full["Product Name"] = df_factory_full["Product Name"].str.strip()
    df = pd.merge(df, df_factory_full.drop(columns="Division"), on="Product Name", how="left")
    df["Factory"] = df["Factory"].fillna("Unknown Factory")

    # Convert Dates and compute Lead Time
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="mixed", dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="mixed", dayfirst=True, errors="coerce")
    df["Shipping Lead Time"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df = df.dropna(subset=["Order ID", "Order Date", "Ship Date", "Ship Mode", "State/Province", "Region"])
    df = df[df["Shipping Lead Time"] >= 0]

    df["State/Province"] = df["State/Province"].str.strip().str.title()
    df["Region"] = df["Region"].str.strip().str.title()

    # Routes
    df["Route_State"] = df["Factory"].astype(str) + " -> " + df["State/Province"].astype(str)
    df["Route_Region"] = df["Factory"].astype(str) + " -> " + df["Region"].astype(str)

    # Ship mode classes
    def classify(m):
        return "Expedited" if m in ["Same Day", "First Class"] else "Standard"
    df["Ship Mode Class"] = df["Ship Mode"].apply(classify)
    return df

try:
    df_clean = load_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Full state name to two-letter code (needed by the US map)
US_CODES = dict(x.rsplit(" ", 1) for x in (
    "Alabama AL,Alaska AK,Arizona AZ,Arkansas AR,California CA,Colorado CO,Connecticut CT,Delaware DE,District Of Columbia DC,Florida FL,Georgia GA,Hawaii HI,Idaho ID,Illinois IL,Indiana IN,Iowa IA,Kansas KS,Kentucky KY,Louisiana LA,Maine ME,Maryland MD,Massachusetts MA,Michigan MI,Minnesota MN,Mississippi MS,Missouri MO,Montana MT,Nebraska NE,Nevada NV,New Hampshire NH,New Jersey NJ,New Mexico NM,New York NY,North Carolina NC,North Dakota ND,Ohio OH,Oklahoma OK,Oregon OR,Pennsylvania PA,Rhode Island RI,South Carolina SC,South Dakota SD,Tennessee TN,Texas TX,Utah UT,Vermont VT,Virginia VA,Washington WA,West Virginia WV,Wisconsin WI,Wyoming WY"
).split(","))

# --- SIDEBAR FILTERS ---
st.sidebar.header("Dashboard Filters")
min_date = df_clean["Order Date"].min().date()
max_date = df_clean["Order Date"].max().date()
start_date, end_date = st.sidebar.slider("Order Date Range", min_value=min_date, max_value=max_date,
                                         value=(min_date, max_date), format="YYYY-MM-DD")
all_regions = sorted(df_clean["Region"].unique())
regions = st.sidebar.multiselect("Customer Regions", all_regions, default=all_regions)
state_options = sorted(df_clean[df_clean["Region"].isin(regions)]["State/Province"].unique())
states = st.sidebar.multiselect("Customer States (empty = all)", state_options)
modes = sorted(df_clean["Ship Mode"].unique())
sel_modes = st.sidebar.multiselect("Ship Mode", modes, default=modes)
threshold = st.sidebar.number_input("Delay threshold (days)", min_value=0,
                                    value=int(df_clean["Shipping Lead Time"].mean()))
min_orders = st.sidebar.slider("Minimum orders to rank a route", 1, 50, 5)

df = df_clean[
    df_clean["Order Date"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))
    & df_clean["Region"].isin(regions)
    & df_clean["State/Province"].isin(states or state_options)
    & df_clean["Ship Mode"].isin(sel_modes)
].copy()
if df.empty:
    st.warning("No shipping data found matching the selected filters.")
    st.stop()
df["Delayed"] = df["Shipping Lead Time"] > threshold

def kpis(data, key):
    k = data.groupby(key).agg(
        avg_lead_time=("Shipping Lead Time", "mean"),
        lead_time_std=("Shipping Lead Time", "std"),
        orders=("Order ID", "nunique"),
        delay_pct=("Delayed", "mean"),
    ).reset_index()
    k["lead_time_std"] = k["lead_time_std"].fillna(0)
    k["delay_pct"] *= 100
    lo, hi = k["avg_lead_time"].min(), k["avg_lead_time"].max()
    k["efficiency_score"] = 100 * (hi - k["avg_lead_time"]) / (hi - lo) if hi > lo else 100.0
    return k

routes = kpis(df, "Route_State")
ranked = routes[routes["orders"] >= min_orders]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Orders", f"{df['Order ID'].nunique():,}")
c2.metric("Avg Lead Time", f"{df['Shipping Lead Time'].mean():.1f} Days")
c3.metric("Delay Frequency", f"{df['Delayed'].mean() * 100:.1f}%")
c4.metric("Total Sales", f"${df['Sales'].sum():,.2f}")

def bar(data, title, color):
    fig = px.bar(data, x="avg_lead_time", y="Route_State", orientation="h", color="efficiency_score",
                 color_continuous_scale=color, range_color=[0, 100],
                 hover_data=["orders", "delay_pct"], title=title)
    fig.update_layout(yaxis=dict(autorange="reversed"), height=420)
    st.plotly_chart(fig, use_container_width=True)

tab1, tab2, tab3, tab4 = st.tabs(["Route Efficiency Overview", "Geographic Map",
                                  "Ship Mode Comparison", "Route Drill-Down"])

with tab1:
    if ranked.empty:
        st.info("No route meets the minimum order count. Lower it in the sidebar.")
    else:
        left, right = st.columns(2)
        with left:
            bar(ranked.nsmallest(10, "avg_lead_time"), "Top 10 Most Efficient Routes", "rdylgn")
        with right:
            bar(ranked.nlargest(10, "avg_lead_time"), "Bottom 10 Least Efficient Routes", "rdylgn")
    st.subheader("Route Performance Leaderboard (fastest first)")
    st.dataframe(ranked.sort_values("avg_lead_time").round(1), use_container_width=True, hide_index=True)
    st.subheader("Factory to Region Routes")
    st.dataframe(kpis(df, "Route_Region").sort_values("avg_lead_time").round(1),
                 use_container_width=True, hide_index=True)

with tab2:
    state_kpi = kpis(df, "State/Province")
    state_kpi["code"] = state_kpi["State/Province"].map(US_CODES)
    fig_map = px.choropleth(state_kpi.dropna(subset=["code"]), locations="code", locationmode="USA-states",
                            color="avg_lead_time", scope="usa", color_continuous_scale="rdylgn_r",
                            hover_name="State/Province", hover_data=["orders", "delay_pct"])
    factories = df[["Factory", "Factory Latitude", "Factory Longitude"]].dropna().drop_duplicates()
    fig_map.add_trace(go.Scattergeo(lat=factories["Factory Latitude"], lon=factories["Factory Longitude"],
                                    text=factories["Factory"], mode="markers", name="Factories",
                                    marker=dict(size=12, symbol="star", color="black")))
    fig_map.update_layout(height=550)
    st.plotly_chart(fig_map, use_container_width=True)
    st.caption("Map covers US states. Canadian provinces appear in the tables and charts.")

    st.subheader("Regional Bottlenecks")
    fig_reg = px.scatter(kpis(df, "Region"), x="orders", y="avg_lead_time", size="orders",
                         color="delay_pct", text="Region", color_continuous_scale="rdbu_r")
    st.plotly_chart(fig_reg, use_container_width=True)
    st.markdown("**Congestion-prone states** (above-average volume and above-average lead time)")
    congested = state_kpi[(state_kpi["orders"] > state_kpi["orders"].mean())
                          & (state_kpi["avg_lead_time"] > df["Shipping Lead Time"].mean())]
    st.dataframe(congested.drop(columns="code").sort_values("avg_lead_time", ascending=False).round(1),
                 use_container_width=True, hide_index=True)

with tab3:
    st.plotly_chart(px.box(df, x="Ship Mode", y="Shipping Lead Time", color="Ship Mode"),
                    use_container_width=True)
    for key in ["Ship Mode", "Ship Mode Class"]:
        st.markdown(f"**Cost-time summary by {key}** (descriptive)")
        table = df.groupby(key).agg(
            avg_lead_time=("Shipping Lead Time", "mean"), delay_rate=("Delayed", "mean"),
            orders=("Order ID", "nunique"), avg_cost=("Cost", "mean"), avg_profit=("Gross Profit", "mean"))
        table["delay_rate"] *= 100
        st.dataframe(table.round(2), use_container_width=True)

with tab4:
    state = st.selectbox("Choose State", sorted(df["State/Province"].unique()))
    sd = df[df["State/Province"] == state]
    d1, d2, d3 = st.columns(3)
    d1.metric("Orders", f"{sd['Order ID'].nunique():,}")
    d2.metric("Avg Lead Time", f"{sd['Shipping Lead Time'].mean():.1f} Days")
    d3.metric("Delay Frequency", f"{sd['Delayed'].mean() * 100:.1f}%")
    st.dataframe(kpis(sd, "Route_State").round(1), use_container_width=True, hide_index=True)

    st.subheader("Order Shipment Timeline (latest 25 orders)")
    latest = sd.sort_values("Order Date", ascending=False).drop_duplicates("Order ID").head(25)
    fig_t = px.timeline(latest, x_start="Order Date", x_end="Ship Date", y="Order ID", color="Ship Mode",
                        hover_data=["City", "Factory", "Shipping Lead Time"])
    fig_t.update_layout(height=600)
    st.plotly_chart(fig_t, use_container_width=True)
    st.dataframe(sd[["Order ID", "Order Date", "Ship Date", "Shipping Lead Time", "Ship Mode", "City",
                     "Factory", "Product Name", "Sales", "Gross Profit"]]
                 .sort_values("Order Date", ascending=False), use_container_width=True, hide_index=True)
