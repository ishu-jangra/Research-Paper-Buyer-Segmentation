"""Buyer Segmentation & Investment Profiling - Streamlit dashboard.
Run:  streamlit run app.py   (keep clients_segmented.csv and model_results.json in the same folder)
"""
import os, json
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st

st.set_page_config(page_title="Buyer Segmentation - Parcl", page_icon="🏢", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["US Self-Funded Home Buyers", "US Loan-Financed Home Buyers", "US Investors", "International Buyers", "Corporate Accounts", "Volume Buyers"]
COL = dict(zip(ORDER, ["#8D99AE", "#2A9D8F", "#1F3A5F", "#E9A23B", "#6D597A", "#D1495B"]))
DESC = {
 "US Self-Funded Home Buyers": ("US clients buying for personal use without a loan.", "Sell on lifestyle and location; no financing offer needed."),
 "US Loan-Financed Home Buyers": ("US clients buying for personal use who applied for a loan.", "Pair listings with mortgage partners and pre-approval tools."),
 "US Investors": ("US clients buying as an investment (38% also use a loan).", "Market yield, rental demand and portfolio-style offers."),
 "International Buyers": ("Clients living outside the USA (UK, Canada, Germany, France and others).", "Run country-specific campaigns with cross-border purchase support."),
 "Corporate Accounts": ("Company clients. They buy about as many units as individuals.", "Assign account managers; do not treat as bulk buyers by default."),
 "Volume Buyers": ("Small group buying 7+ units each (nearly double the revenue per client).", "Give a dedicated relationship manager and early access to new stock."),
}


@st.cache_data
def load():
    d = pd.read_csv(os.path.join(HERE, "clients_segmented.csv"))
    r = json.load(open(os.path.join(HERE, "model_results.json")))
    return d, r


df, R = load()
st.title("🏢 Buyer Segmentation & Investment Profiling")
st.caption("Machine-learning segmentation of 2,000 Parcl clients (K-Means, 6 segments) joined with 7,305 completed unit sales. Use the sidebar to filter every view.")

# ---------------- filters ----------------
st.sidebar.header("Filters")
countries = st.sidebar.multiselect("Country", sorted(df.country.unique()), default=sorted(df.country.unique()))
reg_opts = sorted(df[df.country.isin(countries)].region.unique())
regions = st.sidebar.multiselect("Region (leave empty = all)", reg_opts, default=[])
purpose = st.sidebar.multiselect("Acquisition purpose", sorted(df.acquisition_purpose.unique()), default=sorted(df.acquisition_purpose.unique()))
ctype = st.sidebar.multiselect("Client type", sorted(df.client_type.unique()), default=sorted(df.client_type.unique()))
d = df[df.country.isin(countries) & df.acquisition_purpose.isin(purpose) & df.client_type.isin(ctype)]
if regions: d = d[d.region.isin(regions)]
st.sidebar.metric("Clients in view", f"{len(d):,} / {len(df):,}")
if len(d) < 20:
    st.warning("Fewer than 20 clients match these filters. Widen them to get reliable numbers."); st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["1. Segmentation overview", "2. Investor behaviour", "3. Geographic analysis", "4. Segment insights", "5. Model & method"])

# ---------------- 1 ----------------
with tab1:
    c = st.columns(5)
    c[0].metric("Clients", f"{len(d):,}"); c[1].metric("Investment buyers", f"{d.investment.mean()*100:.1f}%"); c[2].metric("Applied for loan", f"{d.loan.mean()*100:.1f}%")
    c[3].metric("Avg spend per client", f"{d.total_spend.mean():,.0f}"); c[4].metric("Avg satisfaction", f"{d.satisfaction_score.mean():.2f} / 5")
    cnt = d.segment.value_counts().reindex(ORDER).fillna(0).reset_index(); cnt.columns = ["Segment", "Clients"]; cnt["Share %"] = (cnt.Clients / cnt.Clients.sum() * 100).round(1)
    l, r = st.columns(2)
    l.plotly_chart(px.bar(cnt, x="Segment", y="Clients", color="Segment", color_discrete_map=COL, text="Share %", title="Clients per segment").update_traces(texttemplate="%{text}%").update_layout(showlegend=False, xaxis_title=""), width="stretch")
    r.plotly_chart(px.pie(cnt, names="Segment", values="Clients", hole=.5, color="Segment", color_discrete_map=COL, title="Segment distribution"), width="stretch")
    s = d.sample(min(len(d), 1500), random_state=1)
    st.plotly_chart(px.scatter(s, x="pc1", y="pc2", color="segment", color_discrete_map=COL, category_orders={"segment": ORDER}, opacity=.6, title="Segments on two principal components (PCA view of the model features)",
                               labels={"pc1": f"PC1 ({R['pca_var'][0]*100:.0f}% of variance)", "pc2": f"PC2 ({R['pca_var'][1]*100:.0f}%)"}), width="stretch")
    st.caption("Honest reading: most segments overlap heavily in this view. Only Volume Buyers separate clearly. The segments are defined mainly by purpose, financing, geography and client type.")
    st.dataframe(pd.DataFrame([{"Segment": k, "Who they are": v[0], "Suggested action": v[1]} for k, v in DESC.items()]), hide_index=True, width="stretch")

# ---------------- 2 ----------------
with tab2:
    g = d.groupby("segment").agg(Clients=("client_id", "size"), Investment=("investment", lambda x: x.mean() * 100), Loan=("loan", lambda x: x.mean() * 100), Units=("units", "mean"),
                                 Spend=("total_spend", "mean"), AvgPrice=("avg_price", "mean"), Satisfaction=("satisfaction_score", "mean")).reindex(ORDER).dropna(subset=["Clients"]).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.bar(g, x="segment", y="Investment", color="segment", color_discrete_map=COL, title="Investment purchases (% of clients)", labels={"segment": "", "Investment": "%"}).update_layout(showlegend=False), width="stretch")
    b.plotly_chart(px.bar(g, x="segment", y="Loan", color="segment", color_discrete_map=COL, title="Loan applied (% of clients)", labels={"segment": "", "Loan": "%"}).update_layout(showlegend=False), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(g, x="segment", y="Spend", color="segment", color_discrete_map=COL, title="Average total spend per client", labels={"segment": "", "Spend": "Spend"}).update_layout(showlegend=False), width="stretch")
    b.plotly_chart(px.bar(g, x="segment", y="Units", color="segment", color_discrete_map=COL, title="Average units bought per client", labels={"segment": "", "Units": "Units"}).update_layout(showlegend=False), width="stretch")
    st.plotly_chart(px.box(d, x="segment", y="total_spend", color="segment", color_discrete_map=COL, category_orders={"segment": ORDER}, title="Spend distribution by segment", labels={"segment": "", "total_spend": "Total spend"}).update_layout(showlegend=False), width="stretch")
    ct = pd.crosstab(d.acquisition_purpose, d.loan_applied, normalize="index").mul(100).round(1)
    a, b = st.columns(2)
    a.markdown("**Loan use by purpose (% of row)**"); a.dataframe(ct, width="stretch")
    ch = pd.crosstab(d.segment, d.referral_channel, normalize="index").mul(100).round(1).reindex(ORDER).dropna(how="all"); b.markdown("**Referral channel mix by segment (%)**"); b.dataframe(ch, width="stretch")
    st.info("Spend per client is statistically similar between investment and personal-use buyers, between companies and individuals, and between loan and no-loan clients. The large spend gap is Volume Buyers (7+ units).")

# ---------------- 3 ----------------
with tab3:
    cc = d.groupby("country").agg(Clients=("client_id", "size"), Investment=("investment", lambda x: x.mean() * 100), Loan=("loan", lambda x: x.mean() * 100), Spend=("total_spend", "mean")).reset_index()
    cc["iso"] = cc.country.map({"USA": "United States", "UK": "United Kingdom"}).fillna(cc.country)
    st.plotly_chart(px.choropleth(cc, locations="iso", locationmode="country names", color="Clients", hover_data=["Investment", "Loan", "Spend"], color_continuous_scale="Blues", title="Clients by country (hover for investment %, loan %, spend)").update_layout(margin=dict(l=0, r=0, t=40, b=0)), width="stretch")
    ST = {"California": "CA", "Oregon": "OR", "Arizona": "AZ", "Nevada": "NV", "Colorado": "CO", "Utah": "UT", "Virginia": "VA", "Wyoming": "WY", "Kansas": "KS", "Ohio": "OH", "Washington": "WA", "Texas": "TX", "Florida": "FL", "New York": "NY", "Georgia": "GA"}
    us = d[d.country == "USA"]
    if len(us):
        sg = us.groupby("region").agg(Clients=("client_id", "size"), Investment=("investment", lambda x: x.mean() * 100), Spend=("total_spend", "mean")).reset_index(); sg["st"] = sg.region.map(ST)
        st.plotly_chart(px.choropleth(sg, locations="st", locationmode="USA-states", scope="usa", color="Clients", hover_name="region", hover_data=["Investment", "Spend"], color_continuous_scale="Teal", title="US clients by state").update_layout(margin=dict(l=0, r=0, t=40, b=0)), width="stretch")
    ct = pd.crosstab(d.country, d.segment).reindex(columns=ORDER, fill_value=0); ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    st.plotly_chart(px.bar(ct.reset_index().melt("country", var_name="Segment", value_name="Clients"), x="country", y="Clients", color="Segment", color_discrete_map=COL, category_orders={"Segment": ORDER}, title="Segment mix by country").update_layout(xaxis_title=""), width="stretch")
    top = d.region.value_counts().head(15).index; rg = pd.crosstab(d[d.region.isin(top)].region, d[d.region.isin(top)].segment).reindex(columns=ORDER, fill_value=0); rg = rg.loc[rg.sum(axis=1).sort_values(ascending=False).index]
    st.plotly_chart(px.bar(rg.reset_index().melt("region", var_name="Segment", value_name="Clients"), x="region", y="Clients", color="Segment", color_discrete_map=COL, category_orders={"Segment": ORDER}, title="Segment mix in the 15 largest regions (current filters)").update_layout(xaxis_title=""), width="stretch")
    st.markdown("**Country table**"); st.dataframe(cc.drop(columns="iso").sort_values("Clients", ascending=False).round(1), hide_index=True, width="stretch")

# ---------------- 4 ----------------
with tab4:
    st.subheader("Descriptive statistics per segment")
    cols = {"age": "Age", "satisfaction_score": "Satisfaction", "units": "Units bought", "total_spend": "Total spend", "avg_price": "Avg unit price"}
    stat = d.groupby("segment")[list(cols)].agg(["mean", "std", "min", "median", "max"]).round(1).reindex(ORDER).dropna(how="all")
    stat.columns = [f"{cols[a]} - {b}" for a, b in stat.columns]; st.dataframe(stat, width="stretch")
    prof = d.groupby("segment").agg(Clients=("client_id", "size"), Investment=("investment", lambda x: x.mean() * 100), Loan=("loan", lambda x: x.mean() * 100), International=("international", lambda x: x.mean() * 100), Company=("is_company", lambda x: x.mean() * 100), Male=("gender", lambda x: (x == "M").mean() * 100)).reindex(ORDER).dropna(how="all").round(1)
    prof["Share of clients %"] = (prof.Clients / prof.Clients.sum() * 100).round(1); prof["Share of revenue %"] = (d.groupby("segment").total_spend.sum().reindex(ORDER) / d.total_spend.sum() * 100).round(1)
    st.dataframe(prof, width="stretch")
    st.subheader("Segment deep-dive")
    pick = st.selectbox("Segment", [s for s in ORDER if s in d.segment.unique()]); sub = d[d.segment == pick]
    who, act = DESC[pick]; st.markdown(f"**Who:** {who}  \n**Suggested action:** {act}")
    m = st.columns(4); m[0].metric("Clients", f"{len(sub):,}"); m[1].metric("Avg spend", f"{sub.total_spend.mean():,.0f}"); m[2].metric("Avg units", f"{sub.units.mean():.1f}"); m[3].metric("Avg satisfaction", f"{sub.satisfaction_score.mean():.2f}")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(sub, x="age", nbins=25, title="Age distribution", color_discrete_sequence=[COL[pick]]), width="stretch")
    b.plotly_chart(px.bar(sub.country.value_counts().head(8).reset_index(), x="country", y="count", title="Top countries", color_discrete_sequence=[COL[pick]]), width="stretch")
    out = sub[["client_id", "client_type", "gender", "age", "country", "region", "acquisition_purpose", "loan_applied", "referral_channel", "satisfaction_score", "units", "total_spend", "segment"]]
    st.download_button("Download this segment (CSV)", out.to_csv(index=False).encode(), f"segment_{pick.replace(' ', '_')}.csv", "text/csv")

# ---------------- 5 ----------------
with tab5:
    st.subheader("Model quality (computed on all 2,000 clients, not affected by filters)")
    m = st.columns(4); m[0].metric("Silhouette (K-Means, k=6)", f"{R['sil_final']:.3f}", help="Above 0.5 = strong structure, 0.25-0.5 = reasonable, below 0.25 = weak"); m[1].metric("K-Means vs Hierarchical agreement (ARI)", f"{R['ari_km_hc']:.2f}")
    m[2].metric("Stability (80% resamples, ARI)", f"{R['stability']:.2f}"); m[3].metric("Davies-Bouldin", f"{R['db_final']:.2f}", help="Lower is better")
    ks = sorted(int(k) for k in R["sil_km"]); fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=[R["sil_km"][str(k)] for k in ks], name="K-Means", mode="lines+markers")); fig.add_trace(go.Scatter(x=ks, y=[R["sil_hc"][str(k)] for k in ks], name="Hierarchical (Ward)", mode="lines+markers"))
    fig.add_hline(y=.25, line_dash="dash", line_color="red", annotation_text="0.25 weak-structure line"); fig.update_layout(title="Silhouette score by number of clusters", xaxis_title="k", yaxis_title="Silhouette", yaxis_range=[0, .4]); 
    ik = sorted(int(k) for k in R["inertia"]); fig2 = px.line(x=ik, y=[R["inertia"][str(k)] for k in ik], markers=True, title="Elbow method", labels={"x": "k", "y": "Inertia"})
    a, b = st.columns(2); a.plotly_chart(fig2, width="stretch"); b.plotly_chart(fig, width="stretch")
    st.markdown("""
**Features used:** age, satisfaction score, client type, acquisition purpose, loan applied, international flag, referral channel (one-hot), units bought, total spend, average unit price (from the properties file).
**Scaling:** StandardScaler on all features; each categorical variable is weighted so it counts as one feature.
**Why k = 6:** highest K-Means silhouette across k = 2-8, the highest K-Means/Hierarchical agreement among k = 3-6 (moderate, ARI 0.53), and stable under 80% resampling (ARI 0.78).
**Region** (57 values) is used for the geographic analysis only. Putting it in the model lowered silhouette from 0.155 to 0.128.
""")
    st.warning("Silhouette 0.155 means the clusters are weakly separated: segments are defined by purpose, financing, geography and client type, not by clear gaps in the data. Use them as practical marketing groups, not as natural species of buyer.")
