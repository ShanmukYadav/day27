# ZeptoFresh Case Study — Assignment Submission

**PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**  
**Week 05 · Day 27 · AM & PM Sessions**

---

## 📦 Repository Structure

```
zeptofresh_assignment/
│
├── README.md                 ← This file
│
├── Part_A_AM.docx            ← Data Quality Diagnosis (AM Session)
├── Part_A_PM.docx            ← Data Quality Diagnosis (PM Session)
│
├── Part_B_AM.docx            ← Distribution Analysis (AM Session)
├── Part_B_PM.docx            ← Distribution Analysis (PM Session)
│
├── Part_C_AM.docx            ← Correlation Interpretation (AM Session)
├── Part_C_PM.docx            ← Correlation Interpretation (PM Session)
│
├── Part_D_AM.docx            ← Bimodal Pattern Analysis (AM Session)
├── Part_D_PM.docx            ← Bimodal Pattern Analysis (PM Session)
│
└── generate_all.js           ← Source script to regenerate all files
```

---

## 🏢 Case Background

**ZeptoFresh** operates 350+ micro-fulfillment hubs across 25 Indian cities with a promise of **15-minute delivery** for groceries and ready-to-eat meals.

The analytics team is performing **Exploratory Data Analysis (EDA)** on **110,000 order records from Q2 2025** before building a late delivery risk prediction model.

**Dataset:** 18 columns including `order_id`, `hub_id`, `city`, `order_category`, `order_value_Rs`, `delivery_time_mins`, `prep_time_mins`, `rider_distance_km`, `rain_flag`, `customer_rating`, and more.

---

## 📄 Part-by-Part Summary

### Part A — Data Quality Diagnosis

**Objective:** Identify 4 distinct data quality problems from the EDA observations and provide specific treatments.

| # | Problem | Column | Issue Type | Treatment |
|---|---------|--------|------------|-----------|
| 1 | Zero delivery times | `delivery_time_mins` | Data Entry Error | Hub-hour median imputation |
| 2 | Extreme order value (₹2.95L) | `order_value_Rs` | Point Outlier | IQR capping + anomaly log |
| 3 | Negative prep times | `prep_time_mins` | Impossible Value | Category-median imputation |
| 4 | Null and zero-value ratings | `customer_rating` | Missing + Invalid | Regression imputation + missingness flag |

**Key Insight:** Missing values are NOT treated generically — each issue has a domain-appropriate fix (e.g., regression imputation for ratings due to its r=+0.63 correlation with `tip_amount_Rs`).

---

### Part B — Distribution Analysis

**Objective:** Interpret the delivery time distribution (Mean=18.4, Median=14.2), sketch an ASCII histogram, and recommend a transformation.

**Findings:**
- **Shape:** Right-skewed (positively skewed) — Mean > Median indicates a long right tail from extreme delivery delays
- **ASCII Histogram:** Peaks at 10–15 mins (~35% of orders); long tail extending to 142 mins
- **Recommended Transformation:** `log1p(delivery_time_mins)` — compresses the right tail, reduces skewness, safe for zero values
- **Target Variable Definition:** `is_late = 1` if `delivery_time_mins ≥ 30` (based on VP Operations' churn threshold)

---

### Part C — Correlation Interpretation

**Objective:** Critically evaluate the product manager's causal claim about refunds and delivery time (r = +0.74).

**PM's Claim:** *"Late deliveries cause refunds. Solving delay will eliminate refunds."*

**What's Wrong:**
1. **Logical fallacy** — *Post hoc ergo propter hoc*: correlation ≠ causation
2. **Elimination claim is unjustified** — refunds have independent causes (wrong items, quality, packaging)
3. **r² = 0.55** — only 55% of refund variance is explained by delivery time; 45% remains unexplained

**What Correlation Actually Means:** A strong positive linear association — as delivery time increases, refund probability tends to increase. No causal direction is implied.

**Key Confounders Identified:**
- `rain_flag` — simultaneously delays delivery AND increases customer frustration
- `order_category` — perishable/time-sensitive items have higher refund rates AND longer prep times
- `hub_id` — underperforming hubs drive both higher delivery times and higher complaint rates
- `customer_tenure_days` — new customers have lower delay tolerance AND may live farther from hubs

---

### Part D — Bimodal Pattern in Tier-1 Cities

**Objective:** Explain the bimodal distribution in Mumbai & Bangalore (peaks at 12–14 mins and 28–32 mins) and its modeling implications.

**Operational Reasons:**
1. **Dual hub topology** — Express hubs (≤2 km) vs Extended hubs (2–8 km) mixed in same city data
2. **Peak vs off-peak traffic** — metros have extreme traffic variance; smaller cities do not
3. **Order category mix** — quick-prep vs assembly-heavy orders create two natural delivery time clusters
4. **Rider availability variance** — immediate assignment vs queue wait produces two delivery time modes

**Why It Must Be Addressed Before Modeling:**
- Mean imputation places values in the valley between modes — a value that doesn't represent either population
- StandardScaler z-scores are distorted when mean is non-representative
- Single 30-min threshold misclassifies the 28–32 min mode as uniformly "late"
- Model may learn city-level spurious correlations instead of the true causal features

**Recommended Fix:**
```python
# Stratify by city tier
df['city_tier'] = df['city'].apply(lambda x: 'metro' if x in ['Mumbai', 'Bangalore'] else 'smaller')

# Train separate models or add interaction features
df['peak_hour_metro'] = df['order_hour'] * (df['city_tier'] == 'metro').astype(int)

# Or use Gaussian Mixture Model for bimodal distribution
from sklearn.mixture import GaussianMixture
gmm = GaussianMixture(n_components=2)
gmm.fit(df[df['city_tier'] == 'metro'][['delivery_time_mins']])
```

---

## 🧠 Parts E & F — Quick Reference

These parts are answered inline below for completeness.

### Part E — Business Trade-Off: Precision vs Recall

**Question:** Should ZeptoFresh prioritize Precision or Recall when predicting late delivery risk?

**Answer: Prioritize RECALL**

| Metric | What it minimizes | Cost in this context |
|--------|-------------------|----------------------|
| **High Recall** | False Negatives (missed late orders) | Missed intervention → customer churn |
| High Precision | False Positives (unnecessary alerts) | Rider reallocation cost (operational overhead) |

**Justification:**  
Kavya Sharma states: *"If a customer receives delivery in 30+ minutes, churn probability increases significantly."* Customer churn is a long-term revenue loss. A false negative (failing to detect a genuinely late order) causes churn. A false positive (alerting unnecessarily) only causes an unnecessary rider reallocation — a recoverable, bounded cost.

Therefore: **maximize Recall to catch all at-risk orders**, accepting some false positives as the cost of proactive intervention.

> Use **F-beta score with β > 1** (e.g., F2) to formally weight Recall higher than Precision during model evaluation.

---

### Part F — Feature Engineering

| Feature Name | Formula | Rationale |
|---|---|---|
| `delivery_efficiency_ratio` | `rider_distance_km / delivery_time_mins` | Captures rider speed; low ratio = stuck in traffic or delayed handoff |
| `order_complexity_score` | `items_count × prep_time_mins` | High complexity orders take longer to prepare AND deliver; composite risk signal |
| `peak_rain_interaction` | `rain_flag × (1 if order_hour in [8,9,12,13,18,19,20] else 0)` | Rain during rush hours compounds delay risk multiplicatively |

---

## 🛠️ Regenerating the Files

Requirements: Node.js ≥ 16, `docx` npm package

```bash
npm install -g docx
node generate_all.js
```

This will regenerate all 8 `.docx` files in the current directory.

---

## 📚 References

- Tukey, J.W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference*. Cambridge University Press.
- Box, G.E.P. & Cox, D.R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society*, 26(2), 211–243.
- Gelman, A. & Hill, J. (2007). *Data Analysis Using Regression and Multilevel/Hierarchical Models*. Cambridge University Press.

---

*Submitted for Week 05 Day 27 · ZeptoFresh EDA Case Study · IIT Gandhinagar PG Diploma Program*
