# Customer Segmentation & Product Recommendation

**Who are our customers, and what should we recommend to each of them next?**

One year of transactions from a UK online gift retailer (UCI *Online Retail*, 541,909 invoice lines, Dec 2010 – Dec 2011), turned into five customer segments and a product recommender that was **tested on purchases it had not seen**.

📓 **[Full analysis notebook](segmentation_recommendation.ipynb)**

![Segments](images/segments.png)

## Key findings

* **Revenue is concentrated.** The top 20% of customers bring 75% of revenue. November 2011 was the peak month at 2.1× the December–May average.
* **Five segments** (K-Means with k = 4 on behavioural features, plus outlier "key accounts"):

| Segment | Customers | Revenue share | Action |
| --- | --- | --- | --- |
| Loyal UK regulars | 1,819 (42%) | 54% | Protect and grow: personalised cross-sell, early access, volume tiers |
| Key accounts | 130 (3%) | 31% | Account management, cancellation root-cause review |
| International buyers | 352 (8%) | 7% | Country-specific catalogues and shipping thresholds |
| One-time bulk buyers | 936 (22%) | 6% | Win-back within 60–90 days with a reorder reminder |
| One-time small buyers | 1,097 (25%) | 3% | Low-cost automated bestseller emails |

* **Personalised recommendations beat bestseller lists.** Out-of-time test, 10 products each customer had never bought:

| Method | Hit rate | Precision@10 | Lift vs baseline |
| --- | --- | --- | --- |
| Global bestsellers (baseline) | 32.2% | 4.7% | 1.00× |
| Recent global bestsellers | 32.5% | 5.4% | 1.16× |
| Segment bestsellers | 34.9% | 5.9% | 1.26× |
| **Item-to-item similarity** ✔ | **44.3%** | **8.7%** | **1.84×** |

*Hit rate* = share of the 1,947 returning customers who bought at least one recommended product between 1 Sep and 9 Dec 2011. Models used only data before 1 Sep 2011.

![Recommendation evaluation](images/recommendation_eval.png)

**Recommended setup:** item-to-item similarity for customers with purchase history; segment bestsellers as the fallback for new customers.

## Approach

1. **Cleaning:** removed rows without CustomerID (25%), 5,268 duplicates, non-product codes (postage, fees, manual adjustments) and zero prices. Cancellations were kept apart and used as a feature.
2. **Customer features:** recency, frequency, monetary value (RFM), average order value, items per order, product variety, days between orders, cancellation rate, UK vs international.
3. **Outliers:** Isolation Forest set aside the 3% most extreme accounts as "key accounts" rather than deleting them.
4. **Clustering:** log transform and scaling, then K-Means; k chosen with the elbow and silhouette scores plus business usefulness.
5. **Recommendation:** popularity baselines vs segment bestsellers vs item-to-item cosine similarity, evaluated with a time split.
6. **Outputs:** `data/customer_segments.csv` (segment per customer) and `data/recommendations_top10.csv.gz` (10 recommendations per customer).

## Project structure

```
├── segmentation_recommendation.ipynb   # full analysis
├── build_notebook.py / nbrun.py        # rebuild and re-execute the notebook
├── data/   online_retail.csv.gz, customer_segments.csv, recommendations_top10.csv.gz
└── images/
```

**Run:** `pip install -r requirements.txt`, then open the notebook, or run `python build_notebook.py` to re-execute it from scratch.

Rebuilt from my Digital Skola Data Science Bootcamp *Conqueror Project 3* (2026). Data: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (CC BY 4.0).

---
Muhammad Irsyad Dzulfaqor · [LinkedIn](https://www.linkedin.com/in/mirsyaddzulfaqor/) · [GitHub](https://github.com/mirsyaddzulfaqor-tech)
