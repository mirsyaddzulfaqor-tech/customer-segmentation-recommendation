"""Builds and executes segmentation_recommendation.ipynb (run: python build_notebook.py)."""
import sys
sys.path.insert(0, ".")
from nbrun import Notebook

nb = Notebook(".")
nb.md("""
# Customer Segmentation & Product Recommendation (Online Retail)

**Business question:** a UK online gift retailer sells to thousands of wholesale and retail customers. Which customer groups does it have,
and which products should it recommend to each customer next?

This notebook rebuilds my Digital Skola *Conqueror Project 3*: clean one year of transactions, engineer customer-level
behaviour features, cluster customers with K-Means, and build a cluster-based recommender that is **tested on future purchases**.

**Data:** UCI *Online Retail* dataset, 541,909 invoice lines from Dec 2010 to Dec 2011 (`data/online_retail.csv.gz`, public, CC BY 4.0).
""")
nb.code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
raw = pd.read_csv("data/online_retail.csv.gz",
                  dtype={"CustomerID": str, "InvoiceNo": str, "StockCode": str})
raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], format="%m/%d/%Y %H:%M")
print(raw.shape, "|", raw["InvoiceDate"].min().date(), "to", raw["InvoiceDate"].max().date())
raw.head()
""")

nb.md("## 1. Data quality and cleaning")
nb.code("""
print("Missing values (%):")
print((raw.isna().mean() * 100).round(1)[lambda s: s > 0].to_string())
print("Duplicate rows:", raw.duplicated().sum())
print("Cancelled lines (InvoiceNo starts with C):", raw["InvoiceNo"].str.startswith("C").sum())
print("Lines with price <= 0:", (raw["UnitPrice"] <= 0).sum())
non_product = raw.loc[~raw["StockCode"].str.contains(r"\\d"), "StockCode"].value_counts()
print("Non-product codes (postage, manual, discount, fees):", non_product.to_dict())
""")
nb.md("""
**Cleaning decisions**

* **Drop rows without CustomerID (25%).** Customer-level segmentation is impossible without an ID.
* **Drop exact duplicate rows.** Identical lines at the same timestamp are recording errors.
* **Keep cancellations separately.** They are removed from sales, but each customer's cancellation rate becomes a feature.
* **Drop non-product codes** (postage, manual adjustments, discounts and bank charges) and lines with price ≤ 0.
""")
nb.code("""
df = raw.dropna(subset=["CustomerID"]).drop_duplicates()
df = df[df["StockCode"].str.contains(r"\\d") & (df["UnitPrice"] > 0)].copy()
df["is_cancel"] = df["InvoiceNo"].str.startswith("C")
df["Revenue"] = df["Quantity"] * df["UnitPrice"]
cancels = df[df["is_cancel"]]
sales = df[~df["is_cancel"] & (df["Quantity"] > 0)].copy()
print(f"Sales lines: {len(sales):,} | cancellation lines: {len(cancels):,} | customers: {sales['CustomerID'].nunique():,} "
      f"| products: {sales['StockCode'].nunique():,} | revenue: £{sales['Revenue'].sum():,.0f}")
""")

nb.md("## 2. Quick look at the business")
nb.code("""
monthly = sales.set_index("InvoiceDate").resample("MS")["Revenue"].sum()
monthly = monthly[monthly.index < "2011-12-01"]   # December 2011 has only 9 days of data
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
monthly.plot(ax=axes[0], marker="o", color="#4C72B0")
axes[0].set(title="Monthly revenue (£), Dec 2010 - Nov 2011", xlabel="", ylabel="£")
uk_share = sales.groupby(sales["Country"] == "United Kingdom")["Revenue"].sum()
cust_rev = sales.groupby("CustomerID")["Revenue"].sum().sort_values(ascending=False)
top20 = cust_rev.head(int(len(cust_rev) * 0.2)).sum() / cust_rev.sum()
cust_rev.cumsum().div(cust_rev.sum()).reset_index(drop=True).plot(ax=axes[1], color="#55A868")
axes[1].set(title="Cumulative revenue share by customer rank", xlabel="Customers (ranked)", ylabel="Share of revenue")
plt.tight_layout()
print(f"UK share of revenue: {uk_share[True] / uk_share.sum():.0%}")
print(f"Top 20% of customers bring {top20:.0%} of revenue")
print(f"Best month: {monthly.idxmax():%B %Y} (£{monthly.max():,.0f}), {monthly.max() / monthly.iloc[:6].mean():.1f}x the Dec-May average")
""")

nb.md("""
## 3. Customer features

For each customer: **recency**, **frequency** and **monetary value** (RFM), plus behaviour that RFM misses:
basket size, product variety, days between orders, cancellation rate and whether they buy from the UK.
""")
nb.code("""
snapshot = sales["InvoiceDate"].max() + pd.Timedelta(days=1)

def customer_features(s, c, snap):
    g = s.groupby("CustomerID")
    f = pd.DataFrame({
        "recency_days": (snap - g["InvoiceDate"].max()).dt.days,
        "frequency": g["InvoiceNo"].nunique(),
        "monetary": g["Revenue"].sum(),
        "unique_products": g["StockCode"].nunique(),
        "avg_items_per_order": g["Quantity"].sum() / g["InvoiceNo"].nunique(),
    })
    f["avg_order_value"] = f["monetary"] / f["frequency"]
    first_last = g["InvoiceDate"].agg(["min", "max"])
    f["days_between_orders"] = ((first_last["max"] - first_last["min"]).dt.days /
                                (f["frequency"] - 1).replace(0, np.nan)).fillna(365)
    f["cancel_rate"] = (c.groupby("CustomerID")["InvoiceNo"].nunique()
                        .reindex(f.index).fillna(0) / f["frequency"])
    f["is_uk"] = (s.groupby("CustomerID")["Country"].agg(lambda x: x.mode()[0]) == "United Kingdom").astype(int)
    return f

cust = customer_features(sales, cancels, snapshot)
cust.describe().T.round(1)
""")

nb.md("""
## 4. Handle outliers, scale and choose the number of segments

A few huge wholesale accounts would dominate the clusters, so **Isolation Forest** flags the most extreme 3% of customers.
They are set aside as a separate "key accounts" group rather than deleted. Skewed features are log-transformed and standardised.
""")
nb.code("""
feat_cols = ["recency_days", "frequency", "monetary", "unique_products", "avg_items_per_order",
             "avg_order_value", "days_between_orders", "cancel_rate", "is_uk"]
X = cust[feat_cols].copy()
for col in ["frequency", "monetary", "unique_products", "avg_items_per_order", "avg_order_value"]:
    X[col] = np.log1p(X[col])
iso = IsolationForest(contamination=0.03, random_state=RANDOM_STATE).fit(X)
cust["is_outlier"] = iso.predict(X) == -1
print(f"Key-account outliers set aside: {cust['is_outlier'].sum()} customers, "
      f"{cust.loc[cust['is_outlier'], 'monetary'].sum() / cust['monetary'].sum():.0%} of revenue")

core = ~cust["is_outlier"]
scaler = StandardScaler().fit(X[core])
Xs = scaler.transform(X[core])
ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(Xs, km.labels_, sample_size=3000, random_state=RANDOM_STATE))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot(list(ks), inertia, marker="o"); axes[0].set(title="Elbow", xlabel="k")
axes[1].plot(list(ks), sil, marker="o", color="#55A868"); axes[1].set(title="Silhouette", xlabel="k")
for ax in axes: ax.axvline(4, color="#C44E52", ls="--")
plt.tight_layout()
fig.savefig("images/choose_k.png", dpi=110, bbox_inches="tight")
pd.DataFrame({"k": list(ks), "inertia": np.round(inertia), "silhouette": np.round(sil, 3)}).set_index("k")
""")
nb.md("The silhouette score peaks at k = 3, but k = 3 merges the one-time buyers into one group. k = 4 keeps the silhouette close (0.26 vs 0.29), sits where the elbow flattens, and splits one-time buyers into small and bulk orders, which need different campaigns. Four groups are also a manageable number of campaigns for the marketing team.")

nb.code("""
km = KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE).fit(Xs)
cust.loc[core, "cluster"] = km.labels_
cust.loc[~core, "cluster"] = -1
profile = cust.groupby("cluster").agg(
    customers=("frequency", "size"),
    recency_days=("recency_days", "median"),
    orders=("frequency", "median"),
    spend_gbp=("monetary", "median"),
    avg_order_gbp=("avg_order_value", "median"),
    products=("unique_products", "median"),
    cancel_rate=("cancel_rate", "mean"),
    uk_share=("is_uk", "mean"),
    revenue_share=("monetary", lambda s: s.sum() / cust["monetary"].sum()),
).round(2)
profile
""")

nb.md("## 5. Segment personas")
nb.code("""
med = cust.groupby("cluster")[["frequency", "monetary", "is_uk"]].median()
names = {-1: "Key accounts"}
rest = [c for c in med.index if c != -1]
intl = med.loc[rest, "is_uk"].idxmin(); names[intl] = "International buyers"; rest.remove(intl)
loyal = med.loc[rest, "frequency"].idxmax(); names[loyal] = "Loyal UK regulars"; rest.remove(loyal)
small = med.loc[rest, "monetary"].idxmin(); names[small] = "One-time small buyers"; rest.remove(small)
names[rest[0]] = "One-time bulk buyers"
cust["segment"] = cust["cluster"].map(names)
profile.index = profile.index.map(names)
profile = profile.sort_values("revenue_share", ascending=False)
profile
""")
nb.code("""
pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
pts = pd.DataFrame(pca.transform(Xs), columns=["PC1", "PC2"], index=cust.index[core])
pts["segment"] = cust.loc[core, "segment"]
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=pts, x="PC1", y="PC2", hue="segment", s=10, alpha=0.6, ax=axes[0], palette="deep")
axes[0].set(title=f"Customer segments (PCA, {pca.explained_variance_ratio_.sum():.0%} of variance)")
share = profile[["customers", "revenue_share"]].copy()
share["customer_share"] = share["customers"] / share["customers"].sum()
share[["customer_share", "revenue_share"]].plot(kind="barh", ax=axes[1], color=["#8C8C8C", "#4C72B0"])
axes[1].set(title="Share of customers vs share of revenue", xlabel="", ylabel=""); axes[1].invert_yaxis()
plt.tight_layout()
fig.savefig("images/segments.png", dpi=110, bbox_inches="tight")
""")
nb.md("""
| Segment | Who they are | What to do |
| --- | --- | --- |
| **Loyal UK regulars** | Recent, about 5 orders a year, roughly every 6–7 weeks, wide product range. About 42% of customers and over half of revenue. | Protect and grow: early access to new ranges, cross-sell with personalised recommendations, volume tiers. |
| **Key accounts** | The 3% most extreme accounts (very large orders, many cancellations). About 31% of revenue. | Account management: a named contact, cancellation root-cause review, contract pricing. |
| **International buyers** | Non-UK wholesale customers, mid-sized repeat orders. | Country-specific catalogues and shipping thresholds; recommend what sells in their segment. |
| **One-time bulk buyers** | One order of above-average value, about 3 months ago. | Win-back within 60–90 days with a reorder reminder of their basket plus similar items. |
| **One-time small buyers** | One small order, about 4 months ago. | Low-cost automated email with bestsellers; do not spend sales time here. |
""")

nb.md("""
## 6. Product recommendations, tested on future purchases

A recommendation is only useful if the customer actually buys it. To test this honestly, the data is split **in time**:

* **Train:** everything before 1 Sep 2011. Segments and recommenders are built only from this period.
* **Test:** purchases from 1 Sep to 9 Dec 2011, the peak season.

Each returning customer gets **10 products they have never bought before**. Four approaches are compared:

1. **Global bestsellers:** the products bought by the most customers (baseline).
2. **Recent global bestsellers:** the same, using only the last 90 days of the training period.
3. **Segment bestsellers:** recent bestsellers within the customer's own segment.
4. **Item-to-item similarity (collaborative filtering):** products that are often bought by the same customers as the products this customer already buys (cosine similarity).

**Hit rate** is the share of customers who bought at least one of their 10 recommended products. **Precision@10** is the average share of the 10 products they bought.
""")
nb.code("""
from scipy.sparse import csr_matrix

SPLIT = pd.Timestamp("2011-09-01")
train, test = sales[sales["InvoiceDate"] < SPLIT], sales[sales["InvoiceDate"] >= SPLIT]

def segment_customers(s, c, snap):
    f = customer_features(s, c, snap)
    Xf = f[feat_cols].copy()
    for col in ["frequency", "monetary", "unique_products", "avg_items_per_order", "avg_order_value"]:
        Xf[col] = np.log1p(Xf[col])
    out = IsolationForest(contamination=0.03, random_state=RANDOM_STATE).fit(Xf).predict(Xf) == -1
    sc = StandardScaler().fit(Xf[~out])
    f["cluster"] = -1
    f.loc[~out, "cluster"] = KMeans(4, n_init=10, random_state=RANDOM_STATE).fit_predict(sc.transform(Xf[~out]))
    return f

def popularity(s):
    return s.groupby("StockCode")["CustomerID"].nunique().sort_values(ascending=False)

class ItemSimilarity:
    def __init__(self, s):
        ui = s[["CustomerID", "StockCode"]].drop_duplicates()
        self.items = ui["StockCode"].unique()
        self.idx = {it: i for i, it in enumerate(self.items)}
        users = {u: i for i, u in enumerate(ui["CustomerID"].unique())}
        m = csr_matrix((np.ones(len(ui)), (ui["CustomerID"].map(users), ui["StockCode"].map(self.idx))))
        norm = np.sqrt(np.asarray(m.sum(axis=0)).ravel())
        self.sim = (m.T @ m).toarray() / np.outer(norm, norm)
        np.fill_diagonal(self.sim, 0)
    def recommend(self, owned, n=10):
        rows = [self.idx[i] for i in owned if i in self.idx]
        score = self.sim[rows].sum(axis=0)
        score[rows] = -np.inf
        return list(self.items[np.argsort(-score)[:n]])

def top_new(ranking, owned, n=10):
    return [it for it in ranking.index if it not in owned][:n]

f_train = segment_customers(train, cancels[cancels["InvoiceDate"] < SPLIT], SPLIT)
owned = train.groupby("CustomerID")["StockCode"].agg(set)
future = test.groupby("CustomerID")["StockCode"].agg(set)
eval_users = [u for u in f_train.index if u in future.index]
recent = train[train["InvoiceDate"] >= SPLIT - pd.Timedelta(days=90)]
pop_all, pop_recent = popularity(train), popularity(recent)
pop_seg = {c: popularity(recent[recent["CustomerID"].isin(f_train.index[f_train["cluster"] == c])])
           for c in f_train["cluster"].unique()}
item_sim = ItemSimilarity(train)

methods = {
    "Global bestsellers (baseline)": lambda u: top_new(pop_all, owned[u]),
    "Recent global bestsellers": lambda u: top_new(pop_recent, owned[u]),
    "Segment bestsellers": lambda u: top_new(pop_seg[f_train.loc[u, "cluster"]], owned[u]),
    "Item-to-item similarity": lambda u: item_sim.recommend(owned[u]),
}
rows = {}
for name, rec in methods.items():
    hits = np.array([len(set(rec(u)) & future[u]) for u in eval_users])
    rows[name] = {"hit rate": (hits > 0).mean(), "precision@10": hits.mean() / 10}
evaluation = pd.DataFrame(rows).T
evaluation["lift vs baseline"] = evaluation["precision@10"] / evaluation["precision@10"].iloc[0]
print(f"Customers in train: {len(f_train):,} | returning in test period: {len(eval_users):,}")
evaluation.round(3)
""")
nb.code("""
fig, ax = plt.subplots(figsize=(9, 3.5))
ev = evaluation.iloc[::-1]
bars = ax.barh(ev.index, ev["hit rate"], color=["#55A868" if n.startswith("Item") else "#8C8C8C" for n in ev.index])
ax.bar_label(bars, labels=[f"{v:.0%}" for v in ev["hit rate"]], padding=3)
ax.set(title="Customers who bought at least 1 of 10 recommended new products (Sep-Dec 2011)", xlim=(0, 0.55))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
plt.tight_layout()
fig.savefig("images/recommendation_eval.png", dpi=110, bbox_inches="tight")
""")
nb.code("""
seg_rows = []
for c in sorted(f_train["cluster"].unique()):
    us = [u for u in eval_users if f_train.loc[u, "cluster"] == c]
    for name in ["Segment bestsellers", "Item-to-item similarity"]:
        hits = np.array([len(set(methods[name](u)) & future[u]) for u in us])
        seg_rows.append({"train cluster": c, "customers": len(us), "method": name, "hit rate": (hits > 0).mean()})
pd.DataFrame(seg_rows).pivot(index=["train cluster", "customers"], columns="method", values="hit rate").round(3)
""")
nb.md("""
**Result:** item-to-item similarity is clearly the best. Almost half of returning customers bought at least one of the
10 new products it suggested, and its precision is close to double the bestseller baseline. Segment bestsellers beat the global
baseline slightly, so segments add a little signal, but what a customer has already bought is a much stronger guide.

**Recommended setup:** item-to-item similarity for customers with purchase history, and segment bestsellers as the fallback
for brand-new customers (who have no history yet).
""")

nb.md("## 7. Final recommendations for every customer (full year)")
nb.code("""
full_sim = ItemSimilarity(sales)
owned_all = sales.groupby("CustomerID")["StockCode"].agg(set)
desc = sales.groupby("StockCode")["Description"].agg(lambda x: x.mode()[0]).str.strip().str.title()
recs = pd.DataFrame({"CustomerID": owned_all.index,
                     "recommended_products": [full_sim.recommend(o) for o in owned_all]}).explode("recommended_products")
recs["rank"] = recs.groupby("CustomerID").cumcount() + 1
recs["description"] = recs["recommended_products"].map(desc)
recs = recs.rename(columns={"recommended_products": "StockCode"}).merge(
    cust[["segment"]], left_on="CustomerID", right_index=True)
recs.to_csv("data/recommendations_top10.csv.gz", index=False)
cust.drop(columns=["cluster"]).round(2).to_csv("data/customer_segments.csv")

example = cust[cust["segment"] == "Loyal UK regulars"].sort_values("frequency").index[len(cust) // 4]
print(f"Example: customer {example} ({cust.loc[example, 'segment']}). Most-bought products:")
print(sales[sales["CustomerID"] == example].groupby("Description")["Quantity"].sum().nlargest(5).to_string())
print("\\nTop 5 recommendations:")
print(recs[recs["CustomerID"] == example].head(5)[["rank", "StockCode", "description"]].to_string(index=False))
""")
nb.code("""
seg_top = {}
for seg, ids in cust.groupby("segment").groups.items():
    seg_top[seg] = popularity(sales[sales["CustomerID"].isin(ids)]).head(3).index.map(desc).tolist()
pd.DataFrame(seg_top, index=["#1", "#2", "#3"]).T
""")

nb.md("""
## 8. Conclusions

* **Revenue is concentrated.** The top 20% of customers bring about three quarters of revenue, and November is the peak month (about twice the December-May average).
* **Five segments** (four K-Means clusters plus key accounts): Loyal UK regulars and key accounts together bring about 85% of revenue. Loyal UK regulars alone are about 42% of customers and over half of revenue; the two one-time-buyer segments are about 47% of customers but under 10% of revenue.
* **Personalised recommendations work.** In an out-of-time test, item-to-item similarity got almost half of returning customers to buy at least one new suggested product, against about a third for a bestseller list.
* **Next steps:** run the recommendations as an A/B test in the email campaign (recommended products vs bestseller list), and refresh segments monthly.

Outputs: `data/customer_segments.csv` (segment per customer) and `data/recommendations_top10.csv.gz` (10 product recommendations per customer).
""")
nb.save("segmentation_recommendation.ipynb")
print("saved")
