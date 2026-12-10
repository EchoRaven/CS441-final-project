# Why Do Customers Break Up With Their Provider? A Churn Model That Works on Kaggle and Fails in the Wild

CS 441 Final Project (draft report, in my own words before I polish it)

## 1. Summary

I built a customer churn classifier, trained it on a public benchmark, and then tested it on an evaluation set I collected and coded myself from real customer reviews. On the benchmark it looks strong: ROC-AUC around 0.83 and recall up to 0.82. On my self-collected real-world set it collapses to ROC-AUC 0.31, which is worse than random guessing. The interesting part is not that it failed but why. The single strongest predictor, how long someone has been a customer, points in the opposite direction in the two populations. This report is really about that gap between a good benchmark score and a model that would actually be useful.

## 2. Problem and motivation

Telecom and internet providers lose money when a paying customer leaves. If you can flag who is about to churn, you can try to keep them. The two kinds of mistakes are not equal. Missing a churner (a false negative) costs you a customer you could have saved. A false alarm (a false positive) costs you a cheap retention offer sent to someone who was going to stay anyway. I treat a missed churner as roughly 10x more expensive than a false alarm (I use $500 per false negative and $50 per false positive) and use that to compare models, since plain accuracy rewards a model that just predicts "nobody leaves."

## 3. Data

### 3.1 Training data (benchmark, allowed)
I trained on the IBM Telco Customer Churn dataset (7,043 customers, 21 fields, 26.5% churn). It is a standard public churn benchmark. The assignment allows any resource for training, so this is fine for the training half.

### 3.2 Final evaluation data (self-collected, required)
The assignment does not allow a prepared benchmark for the final evaluation. I had to define the problem and build the evaluation set myself. So I collected 33 real customer narratives from public Trustpilot reviews of U.S. home internet providers (Xfinity, Spectrum, AT&T, Verizon Fios, CenturyLink, Frontier) and hand coded each one into the same feature schema as the training data. Every row links to a real public review. Nothing is synthetic.

Coding protocol: for each review I read the text and recorded, where the customer stated it, how long they had been with the provider (converted to months), their monthly bill, their internet type, whether they mentioned a support or protection add-on, and whether they were leaving or staying. Fields the review did not state were left blank and imputed downstream rather than guessed. The churn label is Yes if the person cancelled, switched, or clearly said they were leaving, and No if they renewed, stayed, or were a satisfied current customer.

Final set: 33 cases, 13 churn and 20 stay (39.4% churn). Tenure was stated in 29 cases, monthly charge in 10, and contract length in 0.

### 3.3 Honesty notes on the data
- No review stated a contract length, so Contract is blank for all 33 rows and gets imputed to the training mode. In other words, a feature that matters a lot in training carries no real signal in my evaluation set. That is a property of the data source, not a bug, and it turns out to matter (Section 6).
- Trustpilot and other review sites were the only sources I could read reliably. Reddit, ConsumerAffairs, and BBB were all behind anti-scraping protection, and DSLReports has shut down. Review sites skew toward complaints, so most of my "stay" cases are people who are unhappy but have not actually left.
- Internet type is ambiguous for cable providers, since the Telco schema only has DSL, Fiber optic, and No. I coded gigabit or fiber plans as Fiber optic and slower cable or copper plans as DSL, and marked those rows. This mapping is a judgment call.
- For 6 rows the monthly fee came from a part of the review my one-line audit note did not capture, and I could not reopen the pages to re-verify (they are now WAF-blocked). To keep every value defensible, I filled the one row whose own text says "about $85/month" and blanked the other five fees (they get median-imputed). This is conservative and does not change the conclusions.

## 4. Features and models

### 4.1 Two feature sets
I built a full model on all 19 usable Telco fields, and a reduced model on the 5 features I could realistically read from a free-text review: tenure, monthly charges, contract type, internet service, and tech support. The reduced model is the one that transfers to the real-world set, because a review almost never tells you someone's payment method or paperless-billing flag. All real-world evaluation uses the reduced model.

### 4.2 Models and setup
Preprocessing: median imputation and standardization for numeric fields, most-frequent imputation and one-hot encoding for categoricals, all fit on training only. Models: a trivial baseline (always predict "No"), logistic regression, logistic regression with balanced class weights, a depth-5 decision tree, and a depth-5 tree with balanced class weights. I used an 80/20 stratified split, 5-fold stratified cross-validation, and report an operating threshold of 0.50 plus a recall-oriented 0.40.

## 5. Results

### 5.1 Benchmark (Kaggle internal test, reduced features)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Trivial (always No) | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| LogReg | 0.776 | 0.595 | 0.487 | 0.535 | 0.831 |
| LogReg (balanced) | 0.731 | 0.496 | 0.816 | 0.617 | 0.831 |
| DecisionTree (d=5) | 0.790 | 0.634 | 0.495 | 0.556 | 0.827 |
| DecisionTree (d=5, balanced) | 0.757 | 0.530 | 0.754 | 0.623 | 0.830 |

The balanced logistic regression is the model I would ship on this benchmark. It catches 82% of churners, and on a cost basis it cuts the business cost of the test split from $187,000 (trivial) to about $50,000.

### 5.2 Real-world self-collected set (reduced features)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| LogReg (balanced) | 0.50 | 0.364 | 0.250 | 0.308 | 0.276 | 0.310 |
| LogReg (balanced) | 0.40 | 0.424 | 0.350 | 0.538 | 0.424 | 0.310 |
| DecisionTree (balanced) | 0.50 | 0.394 | 0.111 | 0.077 | 0.091 | 0.256 |
| DecisionTree (balanced) | 0.40 | 0.333 | 0.091 | 0.077 | 0.083 | 0.256 |

The same logistic regression that scored 0.83 AUC on the benchmark scores 0.31 here. An AUC below 0.5 means the model's ranking is anti-correlated with reality: the customers it thinks are safest are actually the ones most likely to leave. The decision tree does something slightly different and arguably worse, predicting "stay" for almost everyone and catching 1 of 13 churners. See `out/shift_comparison.png`.

## 6. Why it collapses

This is the core of the project. The failure is driven by the strongest feature, tenure.

| Median tenure (months) | Churners (Yes) | Stayers (No) |
|---|---|---|
| Training (Telco) | 10 | 38 |
| Real-world (collected) | 84 | 48 |

In the training data, churn is a new-customer problem: the median churner has been around 10 months, the median stayer 38. The model correctly learns that short tenure means higher churn risk. In my real-world set the relationship is inverted: the median churner has been a customer for 84 months (7 years) and the median stayer for 48. On the mean it is even starker, 140 months for churners versus 57 for stayers.

The reason is sampling bias in who writes a review. People do not post a review the week they sign up and quietly cancel. The churners in review data are disproportionately long-loyal customers who put up with a provider for years and finally quit after a price hike or a bad support experience, and then go online to vent. So the model's most trusted rule ("new customers are the flight risk") is exactly backwards for this population, which is enough to push AUC below 0.5.

Two other shifts pile on:
- Feature degradation. Contract and tech support are essentially unobservable in free-text reviews, so both are imputed to a constant across all 33 rows and contribute no signal. In training, contract type is one of the most important churn predictors.
- Out-of-range values. 11 of the 29 real-world tenures exceed 72 months, which is the maximum tenure that exists in the entire training set. The model has literally never seen a customer this old and has to extrapolate.

## 7. Cost view

On the benchmark, choosing the balanced logistic regression over the trivial baseline cuts the modeled retention cost by about 73% ($187k to $50k on the test split), and moving the threshold from 0.50 to 0.40 trades precision for recall, which is the right trade when a missed churner is 10x a false alarm (`out/threshold_analysis_reduced.png`). I am deliberately not leaning on the dollar figures from the 33-case real-world set, because at that size and with that much imputation they are not trustworthy. The real-world takeaway is the ranking collapse, not a precise cost.

## 8. Limitations

- n = 33 is small, and all of it is from one source (Trustpilot), which skews negative.
- Coding reviews into a fixed 5-field schema is lossy and subjective, especially internet type for cable providers.
- Contract and tech support are effectively missing for the whole evaluation set.
- The churn label is my reading of each review, not a confirmed account status.

## 9. What I take away

A strong benchmark number did not survive contact with real data, and the reason was not model capacity or tuning. It was that the evaluation population was different from the training population in a way that inverted the most important feature, plus features that simply are not observable in the real setting. The practical lessons: a single benchmark split tells you almost nothing about deployment, the evaluation data has to resemble where the model will actually run, and you should watch the features for availability and for distribution shift, not just the model's offline accuracy. If I were to continue this, I would collect a larger and more balanced real-world set (including quiet early cancellations, not just long-timer complaints) and retrain on features that are actually observable at decision time.

## Figures and artifacts
- `out/shift_comparison.png`: benchmark vs real-world for the balanced logistic regression
- `out/threshold_analysis_reduced.png`: precision/recall/cost vs threshold
- `out/lr_coefficients_full.png`: what the full model weights
- `out/kaggle_metrics_reduced.csv`, `out/realworld_metrics.csv`: full metric tables
- `eval_realworld.csv`: the 33 self-collected, hand-coded cases
