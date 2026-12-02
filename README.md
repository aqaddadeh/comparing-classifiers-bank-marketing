# Comparing Classifiers: Bank Term-Deposit Marketing

**Practical Application III, UC Berkeley Professional Certificate in Machine Learning & AI**

📓 **Jupyter Notebook:** [comparing_classifiers.ipynb](comparing_classifiers.ipynb)

## Business Problem

A Portuguese bank sells long-term deposits through phone campaigns. Most calls fail: only **~11%** of clients subscribe. Every call costs agent time and can annoy uninterested clients. The goal is a model that **ranks clients by their likelihood of subscribing *before* the call**, so the bank can call the most likely buyers first and capture most subscriptions with far fewer calls.

## Data

- **Source:** [UCI Machine Learning Repository: Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Cortez & Rita, 2014)
- **File:** `data/bank-additional-full.csv`: 41,188 phone contacts from **17 campaigns** (May 2008 – Nov 2010), 20 features plus the target `y`
- **Features:** client attributes (age, job, education, loans…), campaign context (channel, month, prior contacts and outcome), and five social and economic indicators (Euribor rate, employment, price and confidence indices)

**Data preparation**
- Removed 12 duplicate rows.
- **Dropped `duration`.** Call length is only known after the call ends, so including it would leak the answer.
- Replaced `pdays` (96% of values were the 999 "never contacted" sentinel) with a binary `previously_contacted` flag.
- Kept `"unknown"` as its own category; it carries signal (e.g. `default = unknown` converts at 5% vs. 13%).
- Standardized numeric features and one-hot encoded categorical ones inside a scikit-learn `Pipeline`.

## Methodology

1. **EDA and statistical tests.** Chi-square tests (categorical) and Mann-Whitney U tests (continuous), with effect sizes (Cramér's V, rank-biserial).
2. **Baseline.** Always predict "no": 88.7% accuracy, 0 subscribers found.
3. **Default models** (Logistic Regression, KNN, Decision Tree, SVM) on client features only, comparing fit time and accuracy.
4. **Improved models.** All pre-call features, `GridSearchCV` with 5-fold stratified cross-validation, and class balancing.
5. **Evaluation metric: ROC-AUC.** With 89% "no", accuracy rewards a model that never predicts "yes". The bank needs a *ranked call list*, and ROC-AUC measures exactly how well a model ranks subscribers above non-subscribers, independent of any cut-off. I also report precision, recall, F1, and a cumulative gains curve.

## Results

### Default models (client features only)

| Model | Train Time (s) | Train Accuracy | Test Accuracy |
|---|---|---|---|
| Logistic Regression | 0.08 | 0.887 | 0.887 |
| KNN | 0.05 | 0.892 | 0.878 |
| Decision Tree | 0.53 | 0.918 | 0.864 |
| SVM | 49.6 | 0.888 | 0.888 |

None beat the 88.7% baseline in any meaningful way; client attributes alone are weak predictors. The unpruned decision tree overfits (train 91.8% vs. test 86.4%), and SVM is by far the slowest to train. (Train times vary by machine.)

### Tuned models (all pre-call features, held-out test set)

| Model | Best Hyperparameters | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression** | C=0.1, L1 penalty | 0.791 | **0.800** | 0.36 | 0.65 | 0.46 |
| KNN | k=151, uniform | 0.786 | 0.800 | 0.66 | 0.20 | 0.31 |
| Decision Tree | entropy, max_depth=7, min_samples_leaf=20 | 0.783 | 0.800 | 0.44 | 0.61 | 0.51 |
| SVM* | C=0.1, linear kernel | 0.769 | 0.780 | 0.37 | 0.64 | 0.47 |

\*SVM was grid-searched on a stratified 10,000-row sample of the training data because of its training cost.

![ROC curves](images/roc_curves.png)

**Recommended model: Logistic Regression.** It ties for the top ROC-AUC, trains in about a second, and its coefficients translate directly into business rules.

### What this means for the call center

![Cumulative gains](images/confusion_and_gains.png)

| Share of clients called (highest score first) | Share of all subscribers reached |
|---|---|
| Top 10% | 45% |
| Top 20% | **64%** (≈3.2× random calling) |
| Top 30% | 72% |
| Top 50% | 82% |

## Key Findings & Actionable Insights

![Odds ratios](images/odds_ratios.png)

- **Time campaigns to the economy.** The strongest driver is the economic climate: clients subscribe far more when interest rates (Euribor) and employment growth are low. *Scale up calling when rates fall.*
- **Call past successes first.** Clients who said yes in a previous campaign subscribe **65%** of the time vs. 11% overall.
- **Prefer cell phones.** Cellular contacts convert at **~15%** vs. **~5%** for landlines (odds ≈ 0.57× for landline).
- **Rethink the May calling peak.** May had a third of all calls but the lowest conversion (~6%). March, September, October and December convert at 44–50% on small volumes.
- **Target students and retirees.** They convert at ~31% and ~25%; blue-collar clients convert at ~7%.
- **Cap repeat calls.** Subscribers needed fewer calls on average (2.1 vs. 2.6); more attempts lower the odds.
- **Loans don't matter.** Having a housing or personal loan showed no statistically significant link to subscribing (chi-square p > 0.05).

## Next Steps & Recommendations

1. **Pilot the ranked list** with an A/B test against current calling, measuring subscriptions per call and per agent hour.
2. **Set the call cut-off from real costs.** Combine cost per call and value per subscription to choose how far down the list to call.
3. **Validate over time.** Train on earlier months and test on later ones, then retrain regularly as economic conditions shift.
4. **Try ensembles** (random forest, gradient boosting) and probability calibration.
5. **Consolidate the correlated economic indicators** (e.g. PCA) for more stable coefficients.

## Repository Structure

```
├── README.md
├── comparing_classifiers.ipynb      # Full analysis
├── requirements.txt
├── data/
│   ├── bank-additional-full.csv     # Dataset
│   └── bank-additional-names.txt    # Feature descriptions
├── docs/
│   └── CRISP-DM-BANK.pdf            # Moro et al. paper
└── images/                          # Saved figures (PNG)
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook comparing_classifiers.ipynb
```

The full notebook runs in about 5 minutes on a laptop; the grid searches take most of that time.
