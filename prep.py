import pandas as pd, numpy as np
REF = pd.Timestamp("2025-12-31")
def parse_dob(s):
    s = s.strip()
    return pd.to_datetime(s, format="%m/%d/%Y") if "/" in s else pd.to_datetime(s, format="%m-%d-%Y")
def build(cpath="clients.csv", ppath="properties_extracted.csv"):
    c = pd.read_csv(cpath); p = pd.read_csv(ppath)
    # cleaning / normalisation
    for col in ["client_type","gender","country","region","acquisition_purpose","loan_applied","referral_channel","first_name","last_name"]:
        c[col] = c[col].astype(str).str.strip()
    c["client_type"] = c.client_type.str.title().replace({"Corporate": "Company"})
    c["country"] = c.country.str.strip(); c["region"] = c.region.str.strip()
    c = c.drop_duplicates("client_id")
    c["dob"] = c.date_of_birth.apply(parse_dob)
    c["age"] = ((REF - c.dob).dt.days / 365.25).round(1)
    c["loan"] = (c.loan_applied.str.lower() == "yes").astype(int)
    c["investment"] = (c.acquisition_purpose.str.lower() == "investment").astype(int)
    c["is_company"] = (c.client_type == "Company").astype(int)
    c["international"] = (c.country != "USA").astype(int)
    s = p[p.listing_status == "Sold"].copy()
    g = s.groupby("client_ref").agg(units=("listing_id", "size"), total_spend=("sale_price", "sum"), avg_price=("sale_price", "mean"),
                                    max_price=("sale_price", "max"), avg_area=("floor_area_sqft", "mean"),
                                    office_share=("unit_category", lambda x: (x == "Office").mean()), towers=("tower_number", "nunique"))
    c = c.merge(g, left_on="client_id", right_index=True, how="left")
    c["price_per_sqft"] = c.total_spend / s.groupby("client_ref").floor_area_sqft.sum().reindex(c.client_id).values
    return c, p
