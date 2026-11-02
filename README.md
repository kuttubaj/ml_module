# Hotel booking cancellation prediction

This project predicts `is_canceled` for hotel reservations. The hotel wants to overbook rooms that the model expects to be cancelled. The harmful error is a **false positive**: the model predicts cancellation but the guest arrives and there is no room. Therefore the project evaluates an asymmetric business cost:

`cost = 10 × false positives + 1 × false negatives`

## What the project covers

- Basic: CSV inspection, class balance, a stratified 80/20 split, imputation, one-hot encoding, Logistic Regression, ROC-AUC, PR-AUC, and confusion matrix cells.
- Main: missing-data EDA, exact duplicate removal, removal of leakage/post-booking columns, `ColumnTransformer` pipelines, and 5-fold `StratifiedKFold` validation.
- Advanced: comparison of Logistic Regression and Gradient Boosting, threshold selection by business cost, an error analysis-ready confusion matrix, and deployment limits.

## Run

```powershell
python -m pip install pandas numpy matplotlib scikit-learn
python analysis.py
```

The script writes results to `results/`. Do not treat `reservation_status`, `reservation_status_date`, `assigned_room_type`, or `booking_changes` as production features: they are known only after or during later stages of a reservation and would inflate offline results.

## Deployment rule

Score a reservation only after all chosen input fields are available. Send high-risk reservations to the overbooking policy only when the probability exceeds the validation-selected threshold. Monitor cancellation rate, false-positive rate, ADR, hotel type, and country distribution after deployment. Recalibrate or retrain when these distributions materially shift.
