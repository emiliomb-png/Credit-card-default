# Predicting Credit Card Defaults: Logistic Regression vs. Gradient Boosting

This project predicts which credit card accounts will default next month and asks a simple question: does a more complex algorithm (gradient boosting) beat logistic regression and a one-line rule based on last month's payment status?

The short answer from this dataset: no. The three methods perform almost identically, and last month's payment status does most of the work.

## Data

`Data/harbor_bank_credit_portfolio.csv` has 12,000 credit card accounts, one row per account, with a next-month default rate of about 24%.

| Variable | Description |
|---|---|
| `account_id` | Anonymous account identifier |
| `credit_limit` | Approved credit limit |
| `sex`, `education`, `marital_status`, `age` | Demographic variables (**not used for prediction**) |
| `payment_status_m1` to `m6` | Repayment status for the six preceding months, m1 most recent (-1 = paid duly, 0 = current, positive = months of delay) |
| `bill_amount_m1` to `m6` | Monthly statement balances |
| `payment_amount_m1` to `m6` | Monthly payments made |
| `default_next_month` | Outcome: 1 if the account defaulted the following month, 0 otherwise |

**About the data.** This is a reproducible teaching dataset created for a course. Its size and structure are modeled on the UCI "Default of Credit Card Clients" dataset, but it contains no records from that source and must not be represented as an extract from it. It contains no real customer information.

## Method

1. **Split.** Accounts are split 60/20/20 into training, validation and test sets, stratified by default status so each set has the same default rate (training 7,199, validation 2,400, test 2,401 accounts). The random seed is 2026.
2. **Features.** Each is computed from a single account's own data:
   - `max_delay`: the worst payment status over the six months
   - `months_delinquent`: number of the last six months with a payment status of 1 or more
   - `util_m1`: latest bill divided by the credit limit
   - `pay_ratio_m1`: latest payment divided by the latest bill
   - `bill_trend`: change in the bill from month 6 to month 1, relative to the credit limit
3. **Models.**
   - *Baseline rule:* flag accounts with `payment_status_m1 >= 1` (no model is fitted).
   - *Logistic regression:* predictors are winsorized at the 1st and 99th percentiles and standardized, with both steps learned on the training set only.
   - *Gradient boosting* (`gbm`, Bernoulli loss): tuned by 5-fold cross-validation on the training set over tree depth (1, 2, 3, 5) and learning rate (0.02, 0.05), with the number of trees (up to 2,000) chosen by cross-validation. Minimum observations per node is 20 and the bagging fraction is 0.7.
4. **Evaluation.** Validation and test sets are never used to choose anything, so both are clean out-of-sample checks. Measures are AUC (ranking), log loss and Brier score (probability quality) and the calibration slope (ideal = 1). A bootstrap (1,000 resamples) gives intervals for the test-set difference between the two models.
5. **Like-for-like comparison.** The baseline flags every account with `payment_status_m1 >= 1`. Each model reviews the same *number* of accounts, choosing those with the highest predicted risk. A curve of defaults caught as review volume grows shows the comparison at other volumes.
6. **Interpretation** (validation set). Permutation importance (drop in AUC when a variable is shuffled, 20 repeats) and partial dependence for the two most important variables.

Sex, education, marital status and age are not used for scoring.

## How to run

**Requirements:** R and the `gbm` package (`install.packages("gbm")`). Everything else uses base R.

1. Open R or RStudio and open the `Default_risk.R` script.
2. Download and open `harbor_bank_credit_portfolio.csv` in the script.
3. Run `Default_risk.R` from top to bottom.

The boosting tuning step (8 settings with 5-fold cross-validation) can take several minutes. The remaining steps take seconds.

## Key results (test set)

At the same review volume (1,432 of 2,401 test accounts, 587 of which default):

| Method | AUC | Defaulters caught | Precision | Recall |
|---|---|---|---|---|
| Baseline (status >= 1) | 0.862 | 564 | 39.4% | 96.1% |
| Logistic regression | 0.879 | 561 | 39.2% | 95.6% |
| Gradient boosting | 0.877 | 562 | 39.2% | 95.7% |

- The two models rank accounts slightly better overall (higher AUC), but at this review volume all three catch about 96% of defaulters.
- Between roughly 20% and 45% of accounts reviewed, the models catch a few percentage points more defaulters than the baseline. At smaller and larger volumes the three are indistinguishable.
- Gradient boosting adds nothing over logistic regression.
- Last month's payment status (`payment_status_m1`) dominates both models.

## Notes and limitations

- The data is a teaching dataset, and results come from a single train/validation/test split. The differences between methods are small and may partly be noise.
- The analysis predicts default. It does not show that contacting or reviewing an account prevents default; that would require a controlled test.
- Leaving out demographic variables does not guarantee fair outcomes, because other variables can act as stand-ins for them. This project does not include a group-by-group audit.
