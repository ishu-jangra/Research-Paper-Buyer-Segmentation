import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score
from prep import build
from seg import *
NAVY, TEAL, RED, GREY, AMBER, PURP = "#1F3A5F", "#2A9D8F", "#D1495B", "#8D99AE", "#E9A23B", "#6D597A"
COL = dict(zip(ORDER, [GREY, TEAL, NAVY, AMBER, PURP, RED]))
import textwrap
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9, "figure.dpi": 200})
def save(n): plt.tight_layout(); plt.savefig(f"charts/{n}.png"); plt.close()
c, p = build(); R = {}
sold = p[p.listing_status == "Sold"]
R["n_clients"] = len(c); R["n_listings"] = len(p); R["n_sold"] = len(sold); R["sold_pct"] = len(sold) / len(p) * 100
# ---------------- EDA ----------------
R["eda"] = dict(age_mean=c.age.mean(), age_med=c.age.median(), age_min=c.age.min(), age_max=c.age.max(), sat_mean=c.satisfaction_score.mean(), sat_low_pct=(c.satisfaction_score <= 2).mean() * 100,
    inv_pct=c.investment.mean() * 100, loan_pct=c.loan.mean() * 100, company_pct=c.is_company.mean() * 100, usa_pct=(c.country == "USA").mean() * 100, male_pct=(c.gender == "M").mean() * 100,
    channel=c.referral_channel.value_counts(normalize=True).mul(100).round(1).to_dict(), country=c.country.value_counts().to_dict(), units=c.units.value_counts().sort_index().to_dict(),
    spend_mean=c.total_spend.mean(), spend_med=c.total_spend.median(), price_mean=sold.sale_price.mean(), price_med=sold.sale_price.median(), office_pct=(sold.unit_category == "Office").mean() * 100,
    total_revenue=float(sold.sale_price.sum()), n_regions=c.region.nunique(), multi5_n=int((c.units >= 5).sum()), sat_dist=c.satisfaction_score.value_counts().sort_index().to_dict())
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2))
ax[0].hist(c.age, bins=24, color=NAVY); ax[0].set_title("Client age"); ax[0].set_xlabel("Age (years, at 31 Dec 2025)"); ax[0].set_ylabel("Clients")
sd = c.satisfaction_score.value_counts().sort_index(); ax[1].bar(sd.index, sd.values, color=TEAL); ax[1].set_title("Satisfaction score"); ax[1].set_xlabel("Score (1-5)")
ud = c.units.value_counts().sort_index(); ax[2].bar(ud.index, ud.values, color=AMBER); ax[2].set_title("Units bought per client"); ax[2].set_xlabel("Units"); ax[2].set_yscale("log"); save("e1_distributions")
fig, ax = plt.subplots(1, 4, figsize=(10, 3))
for a, (col, ttl) in zip(ax, [("acquisition_purpose", "Purpose"), ("loan_applied", "Loan applied"), ("referral_channel", "Referral channel"), ("client_type", "Client type")]):
    v = c[col].value_counts(normalize=True) * 100; a.bar(v.index, v.values, color=[NAVY, TEAL, AMBER][:len(v)]); a.set_title(ttl); a.tick_params(axis="x", labelsize=8)
    [a.text(i, x + 1, f"{x:.0f}%", ha="center", fontsize=8) for i, x in enumerate(v.values)]; a.set_ylim(0, 100)
ax[0].set_ylabel("% of clients"); save("e2_composition")
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6)); v = c.country.value_counts(); ax[0].barh(v.index[::-1], v.values[::-1], color=NAVY); ax[0].set_title("Clients by country"); ax[0].set_xlabel("Clients")
v = c.region.value_counts().head(12); ax[1].barh(v.index[::-1], v.values[::-1], color=TEAL); ax[1].set_title("Top 12 regions"); ax[1].set_xlabel("Clients"); save("e3_geography")
sold2 = sold.assign(m=pd.to_datetime(sold.transaction_date, format="%m-%d-%Y").dt.to_period("M").astype(str)); mm = sold2.groupby("m").agg(n=("sale_price", "size"), avg=("sale_price", "mean"))
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.bar(mm.index, mm.n, color=NAVY); ax.set_ylabel("Units sold"); ax.tick_params(axis="x", rotation=90, labelsize=7); ax2 = ax.twinx(); ax2.plot(mm.index, mm.avg / 1000, color=RED, marker="o", ms=3); ax2.set_ylabel("Avg price (thousand)", color=RED); ax.set_title("Units sold and average price by month"); save("e4_timeline")
R["month"] = dict(min_n=int(mm.n.min()), max_n=int(mm.n.max()), avg_min=float(mm.avg.min()), avg_max=float(mm.avg.max()))
# relationship tests (the "null results")
def ttest(col, a, b): x, y = c[c[col] == a].total_spend, c[c[col] == b].total_spend; return [float(x.mean()), float(y.mean()), float(stats.ttest_ind(x, y, equal_var=False).pvalue), len(x), len(y)]
tests = {"Investment vs Home": ttest("investment", 1, 0), "Company vs Individual": ttest("is_company", 1, 0), "Loan vs no loan": ttest("loan", 1, 0), "International vs USA": ttest("international", 1, 0)}
R["tests"] = tests; R["tests_units"] = {k: [float(c[c[col] == 1].units.mean()), float(c[c[col] == 0].units.mean()), float(stats.ttest_ind(c[c[col] == 1].units, c[c[col] == 0].units, equal_var=False).pvalue)] for k, col in [("Investment vs Home", "investment"), ("Company vs Individual", "is_company"), ("Loan vs no loan", "loan"), ("International vs USA", "international")]}
R["corr"] = {k: [float(stats.pearsonr(c[a], c[b])[0]), float(stats.pearsonr(c[a], c[b])[1])] for k, (a, b) in {"Satisfaction vs spend": ("satisfaction_score", "total_spend"), "Age vs spend": ("age", "total_spend"), "Age vs loan": ("age", "loan"), "Satisfaction vs units": ("satisfaction_score", "units")}.items()}
R["chi"] = {"Purpose x Loan": float(stats.chi2_contingency(pd.crosstab(c.investment, c.loan))[1]), "Purpose x Country": float(stats.chi2_contingency(pd.crosstab(c.investment, c.international))[1]),
            "Purpose x Channel": float(stats.chi2_contingency(pd.crosstab(c.investment, c.referral_channel))[1]), "Loan x Channel": float(stats.chi2_contingency(pd.crosstab(c.loan, c.referral_channel))[1]), "Purpose x Client type": float(stats.chi2_contingency(pd.crosstab(c.investment, c.is_company))[1])}
R["sat_channel_p"] = float(stats.f_oneway(*[g.satisfaction_score for _, g in c.groupby("referral_channel")])[1]); R["sat_channel"] = c.groupby("referral_channel").satisfaction_score.mean().round(2).to_dict()
fig, ax = plt.subplots(1, 4, figsize=(10, 3), sharey=True)
for a, (k, v) in zip(ax, tests.items()):
    a.bar([k.split(" vs ")[0], k.split(" vs ")[1]], [v[0] / 1e6, v[1] / 1e6], color=[NAVY, GREY], width=.6); a.set_title(k, fontsize=9); a.text(.5, .93, f"p = {v[2]:.2f}", transform=a.transAxes, ha="center", fontsize=8); a.tick_params(axis="x", labelsize=8)
ax[0].set_ylabel("Avg total spend per client (million)"); save("e5_no_difference")
# ---------------- Clustering ----------------
Z = design(c); ks = range(2, 9); R["sil_km"], R["sil_hc"], R["inertia"], R["ch"], R["db"] = {}, {}, {}, {}, {}
for k in ks:
    km = KMeans(k, n_init=20, random_state=42).fit(Z); hc = AgglomerativeClustering(k, linkage="ward").fit(Z)
    R["sil_km"][k] = silhouette_score(Z, km.labels_); R["sil_hc"][k] = silhouette_score(Z, hc.labels_); R["inertia"][k] = km.inertia_; R["ch"][k] = calinski_harabasz_score(Z, km.labels_); R["db"][k] = davies_bouldin_score(Z, km.labels_)
R["inertia"][1] = KMeans(1, n_init=1).fit(Z).inertia_
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2)); kk = sorted(R["inertia"]); ax[0].plot(kk, [R["inertia"][k] for k in kk], marker="o", color=NAVY); ax[0].set_title("Elbow method"); ax[0].set_xlabel("Number of clusters (k)"); ax[0].set_ylabel("Inertia (within-cluster SS)")
ax[1].plot(list(ks), [R["sil_km"][k] for k in ks], marker="o", color=TEAL, label="K-Means"); ax[1].plot(list(ks), [R["sil_hc"][k] for k in ks], marker="s", color=AMBER, label="Hierarchical (Ward)")
ax[1].axhline(.25, color=RED, ls="--", lw=1); ax[1].text(8, .26, "0.25 = weak-structure line", color=RED, fontsize=7, ha="right"); ax[1].set_ylim(0, .4); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("Number of clusters (k)"); ax[1].legend(frameon=False, fontsize=8); save("m1_selection")
K = 6; km = KMeans(K, n_init=50, random_state=42).fit(Z); hc = AgglomerativeClustering(K, linkage="ward").fit(Z)
names = name_clusters(c, km.labels_); c["segment"] = [names[l] for l in km.labels_]; c["hc_label"] = hc.labels_
R["K"] = K; R["ari_km_hc"] = adjusted_rand_score(km.labels_, hc.labels_); R["ari_by_k"] = {k: adjusted_rand_score(KMeans(k, n_init=20, random_state=42).fit_predict(Z), AgglomerativeClustering(k, linkage="ward").fit_predict(Z)) for k in (3, 4, 5, 6)}
rng = np.random.RandomState(0); ar = []
for i in range(30):
    idx = rng.choice(len(Z), int(.8 * len(Z)), replace=False); ar.append(adjusted_rand_score(km.labels_[idx], KMeans(K, n_init=10, random_state=i).fit(Z[idx]).labels_))
R["stability"] = float(np.mean(ar)); R["sil_final"] = float(silhouette_score(Z, km.labels_)); R["ch_final"] = float(calinski_harabasz_score(Z, km.labels_)); R["db_final"] = float(davies_bouldin_score(Z, km.labels_))
# feature-set comparison at k=5
def sil_for(num, cats): Zx = design(c, num, cats); return float(silhouette_score(Zx, KMeans(K, n_init=20, random_state=42).fit_predict(Zx)))
R["featset"] = {"Client attributes only": sil_for(["age", "satisfaction_score", "is_company", "investment", "loan", "international"], ["referral_channel"]), "Client attributes + purchase behaviour (final)": R["sil_final"],
                "Final + 57-level region one-hot": float(silhouette_score(design(c, NUM, ["referral_channel", "region"]), KMeans(K, n_init=20, random_state=42).fit_predict(design(c, NUM, ["referral_channel", "region"]))))}
pca = PCA(2, random_state=0).fit(Z); P = pca.transform(Z); c["pc1"], c["pc2"] = P[:, 0], P[:, 1]; R["pca_var"] = pca.explained_variance_ratio_.tolist()
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for s in ORDER: m = c.segment == s; ax.scatter(c.pc1[m], c.pc2[m], s=9, alpha=.55, color=COL[s], label=f"{s} (n={m.sum()})")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% of variance)"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)"); ax.set_title("Segments projected onto two principal components"); ax.legend(frameon=False, fontsize=7, markerscale=2); save("m2_pca")
lk = linkage(Z, "ward"); fig, ax = plt.subplots(figsize=(7.4, 3.4)); dendrogram(lk, truncate_mode="lastp", p=30, ax=ax, no_labels=True, color_threshold=0, above_threshold_color=NAVY); ax.set_title("Hierarchical clustering (Ward): truncated dendrogram, last 30 merges"); ax.set_ylabel("Merge distance"); save("m3_dendrogram")
# ---------------- Profiles ----------------
c["revenue"] = c.total_spend
prof = c.groupby("segment").agg(clients=("client_id", "size"), age=("age", "mean"), satisfaction=("satisfaction_score", "mean"), company_pct=("is_company", lambda x: x.mean() * 100), investment_pct=("investment", lambda x: x.mean() * 100), loan_pct=("loan", lambda x: x.mean() * 100),
    intl_pct=("international", lambda x: x.mean() * 100), units=("units", "mean"), spend=("total_spend", "mean"), avg_price=("avg_price", "mean"), avg_area=("avg_area", "mean"), office_pct=("office_share", lambda x: x.mean() * 100), revenue=("revenue", "sum")).reindex(ORDER)
prof["client_share"] = prof.clients / len(c) * 100; prof["revenue_share"] = prof.revenue / prof.revenue.sum() * 100; R["profile"] = prof.round(3).reset_index().to_dict("records")
R["channel_by_seg"] = (pd.crosstab(c.segment, c.referral_channel, normalize="index") * 100).round(1).reindex(ORDER).to_dict("index")
R["gender_by_seg"] = (c.groupby("segment").gender.apply(lambda s: (s == "M").mean() * 100)).round(1).reindex(ORDER).to_dict()
R["top_countries_by_seg"] = {s: c[c.segment == s].country.value_counts().head(4).to_dict() for s in ORDER}
R["top_regions_by_seg"] = {s: c[c.segment == s].region.value_counts().head(4).to_dict() for s in ORDER}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); lab = [textwrap.fill(s, 13) for s in ORDER]
ax[0].bar(lab, prof.client_share, color=[COL[s] for s in ORDER]); [ax[0].text(i, v + .8, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold") for i, v in enumerate(prof.client_share)]; ax[0].set_title("Share of clients"); ax[0].tick_params(axis="x", labelsize=6.5); ax[0].set_ylim(0, 45)
ax[1].bar(lab, prof.revenue_share, color=[COL[s] for s in ORDER]); [ax[1].text(i, v + .8, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold") for i, v in enumerate(prof.revenue_share)]; ax[1].set_title("Share of sales revenue"); ax[1].tick_params(axis="x", labelsize=6.5); ax[1].set_ylim(0, 45); save("r1_sizes")
feat = ["age", "satisfaction", "investment_pct", "loan_pct", "intl_pct", "units", "avg_price", "spend"]; flab = ["Age", "Satisfaction", "Investment %", "Loan %", "International %", "Units", "Avg unit price", "Total spend"]
zz = (prof[feat] - c[["age", "satisfaction_score", "investment", "loan", "international", "units", "avg_price", "total_spend"]].mean().values * np.array([1, 1, 100, 100, 100, 1, 1, 1])) / (c[["age", "satisfaction_score", "investment", "loan", "international", "units", "avg_price", "total_spend"]].std().values * np.array([1, 1, 100, 100, 100, 1, 1, 1]))
fig, ax = plt.subplots(figsize=(8, 3.6)); im = ax.imshow(zz.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto"); ax.set_xticks(range(len(flab))); ax.set_xticklabels(flab, rotation=30, ha="right", fontsize=8); ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER, fontsize=8)
for i in range(len(ORDER)):
    for j in range(len(feat)): ax.text(j, i, f"{prof[feat].values[i, j]:.0f}" if feat[j] in ("avg_price", "spend") else f"{prof[feat].values[i, j]:.1f}", ha="center", va="center", fontsize=6.5)
ax.set_title("Segment profile (colour = standard deviations from overall mean)"); plt.colorbar(im, ax=ax, shrink=.8); save("r2_heatmap")
fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.6))
ax[0].bar(lab, prof.investment_pct, color=[COL[s] for s in ORDER]); ax[0].axhline(c.investment.mean() * 100, color="k", ls="--", lw=.8); ax[0].set_title("Investment purchases (%)")
ax[1].bar(lab, prof.loan_pct, color=[COL[s] for s in ORDER]); ax[1].axhline(c.loan.mean() * 100, color="k", ls="--", lw=.8); ax[1].set_title("Loan applied (%)")
ax[2].bar(lab, prof.avg_price / 1000, color=[COL[s] for s in ORDER]); ax[2].axhline(c.avg_price.mean() / 1000, color="k", ls="--", lw=.8); ax[2].set_title("Avg unit price (thousand)")
for a in ax: a.tick_params(axis="x", labelsize=6)
save("r3_behaviour")
ct = pd.crosstab(c.country, c.segment).reindex(columns=ORDER).loc[c.country.value_counts().index]; fig, ax = plt.subplots(figsize=(7, 3.6)); bot = np.zeros(len(ct))
for s in ORDER: ax.bar(ct.index, ct[s], bottom=bot, color=COL[s], label=s); bot += ct[s].values
ax.set_ylabel("Clients"); ax.set_title("Segment mix by country"); ax.legend(frameon=False, fontsize=7); ax.tick_params(axis="x", rotation=30, labelsize=8); save("r4_country")
top = c.region.value_counts().head(10).index; ct = pd.crosstab(c.region, c.segment).reindex(columns=ORDER).loc[top]; fig, ax = plt.subplots(figsize=(7, 3.6)); bot = np.zeros(len(ct))
for s in ORDER: ax.bar(ct.index, ct[s], bottom=bot, color=COL[s], label=s); bot += ct[s].values
ax.set_ylabel("Clients"); ax.set_title("Segment mix in the 10 largest regions"); ax.tick_params(axis="x", rotation=40, labelsize=8); save("r5_region")
# brief-hypotheses checks
vol = c[c.units >= 5]; R["checks"] = {"intl_invest_pct": float(c[c.international == 1].investment.mean() * 100), "usa_invest_pct": float(c[c.international == 0].investment.mean() * 100), "young_loan": float(c[c.age < 35].loan.mean() * 100) if (c.age < 35).any() else None, "n_young": int((c.age < 35).sum()),
    "old_loan": float(c[c.age >= 35].loan.mean() * 100), "company_units": float(c[c.is_company == 1].units.mean()), "indiv_units": float(c[c.is_company == 0].units.mean()), "company_multi5_pct": float((c[c.is_company == 1].units >= 5).mean() * 100), "indiv_multi5_pct": float((c[c.is_company == 0].units >= 5).mean() * 100),
    "hs_sat_spend_top10": float(c[c.total_spend >= c.total_spend.quantile(.9)].satisfaction_score.mean()), "sat_all": float(c.satisfaction_score.mean()), "top10_invest_pct": float(c[c.total_spend >= c.total_spend.quantile(.9)].investment.mean() * 100)}
nv = c[c.segment != "Volume Buyers"]
R["seg_tests"] = {v: float(stats.f_oneway(*[g[v] for _, g in nv.groupby("segment")])[1]) for v in ["age", "satisfaction_score", "total_spend", "avg_price", "units"]}
R["seg_tests"]["channel_chi2"] = float(stats.chi2_contingency(pd.crosstab(c.segment, c.referral_channel))[1])
R["vol_vs_rest"] = {"units": [float(c[c.segment == "Volume Buyers"].units.mean()), float(c[c.segment != "Volume Buyers"].units.mean())], "sat": [float(c[c.segment == "Volume Buyers"].satisfaction_score.mean()), float(c[c.segment != "Volume Buyers"].satisfaction_score.mean())], "sat_p": float(stats.ttest_ind(c[c.segment == "Volume Buyers"].satisfaction_score, c[c.segment != "Volume Buyers"].satisfaction_score, equal_var=False).pvalue)}
R["vol_sat_p_note"] = "welch"
c.drop(columns=["revenue"]).to_csv("clients_segmented.csv", index=False); json.dump(R, open("results.json", "w"), indent=1, default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(prof.round(2).T); print({k: round(R[k], 3) for k in ["ari_km_hc", "stability", "sil_final", "ch_final", "db_final", "pca_var"] if not isinstance(R[k], list)}); print(R["ari_by_k"], R["featset"]); print({k: round(v, 3) for k, v in R["sil_km"].items()}, {k: round(v, 3) for k, v in R["sil_hc"].items()})
print(R["seg_tests"], R["vol_vs_rest"]); print(R["top_countries_by_seg"]); print(R["top_regions_by_seg"]); print(R["channel_by_seg"]); print(R["gender_by_seg"])
