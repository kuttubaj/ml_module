# Hotel Booking Cancellation Prediction

A cost-sensitive classification project that helps hotel revenue teams decide which reservations to flag for overbooking review. It measures the trade-off between filling rooms and holding space for guests who still arrive.

## Results

The business rule assigns a false positive **10×** the cost of a false negative. A false positive flags a reservation as likely to cancel when the guest still arrives. A false negative leaves a cancellation unflagged.

**Business cost = 10 × false positives + 1 × false negatives**

| Holdout metric | Result |
| --- | ---: |
| Selected model | Histogram gradient boosting |
| ROC-AUC | **0.910** |
| Cancellation probability threshold | **0.85** |
| Precision | 97.8% |
| Recall | 14.5% |
| False positives / false negatives | 16 / 4,108 |
| Business cost | 4,268 |

Five-fold validation on the training set selected the model and the threshold of **0.85** by minimizing weighted cost. The held-out results show the trade-off. Most flagged reservations did cancel, and most cancellations went unflagged.

![Validation business cost across thresholds, with the chosen threshold at 0.85](./results/threshold_curve.png)

<details>
<summary>Project screenshot</summary>

![Preview](./screenshot.png)

</details>

## Tech Stack

![Python](https://img.shields.io/badge/Python-24283B?style=flat-square&logo=python&logoColor=7aa2f7)
![pandas](https://img.shields.io/badge/pandas-24283B?style=flat-square&logo=pandas&logoColor=bb9af7)
![scikit-learn](https://img.shields.io/badge/scikit--learn-24283B?style=flat-square&logo=scikitlearn&logoColor=ff9e64)
![Matplotlib](https://img.shields.io/badge/Matplotlib-24283B?style=flat-square)

## Workflow

- Audit the booking data, remove exact duplicates, and exclude fields such as final reservation status and room assignment to reduce leakage.
- Compare logistic regression and histogram gradient boosting with preprocessing fitted in each validation fold.
- Evaluate the selected model on a stratified 20% holdout. Publish the model comparison, threshold sweep, class balance and holdout metrics under [`results/`](./results/).

The analysis uses the bundled [`hotel_bookings.csv`](./hotel_bookings.csv). The original hotel demand study provides context on the variables and collection period. [Hotel Booking Demand Datasets](https://doi.org/10.1016/j.dib.2018.11.126)

## Installation & Run

Clone the repository and run the analysis from its root with Python 3.12. In Windows PowerShell, replace the `source` line with `.\.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/kuttubaj/ml_module.git
cd ml_module
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

Open [`test_metrics.json`](./results/test_metrics.json) for holdout results and [`model_comparison.csv`](./results/model_comparison.csv) for cross-validation results. For operational use, validate on recent bookings and confirm that each input is available at the intended scoring time.
