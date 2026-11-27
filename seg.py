"""Shared segmentation pipeline (used by analysis.py and the dashboard)."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
NUM = ["age", "satisfaction_score", "is_company", "investment", "loan", "international", "units", "total_spend", "avg_price"]
CATS = ["referral_channel"]
def design(c, num=NUM, cats=CATS):
    parts = [StandardScaler().fit_transform(c[num])]
    for cat in cats:
        D = StandardScaler().fit_transform(pd.get_dummies(c[cat], dtype=float))
        parts.append(D / np.sqrt(D.shape[1]))      # each categorical variable carries the same total weight as one numeric variable
    return np.hstack(parts)
def name_clusters(c, lab):
    t = c.assign(cl=lab).groupby("cl").agg(co=("is_company", "mean"), intl=("international", "mean"), units=("units", "mean"), inv=("investment", "mean"), loan=("loan", "mean"))
    names = {}
    for k, r in t.iterrows():
        if r.co > .9: names[k] = "Corporate Accounts"
        elif r.units > 6: names[k] = "Volume Buyers"
        elif r.intl > .9: names[k] = "International Buyers"
        elif r.inv > .9: names[k] = "US Investors"
        elif r.loan > .9: names[k] = "US Loan-Financed Home Buyers"
        else: names[k] = "US Self-Funded Home Buyers"
    assert len(set(names.values())) == len(names) == len(t), names
    return names
ORDER = ["US Self-Funded Home Buyers", "US Loan-Financed Home Buyers", "US Investors", "International Buyers", "Corporate Accounts", "Volume Buyers"]
