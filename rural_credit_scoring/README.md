# AI-Based Credit Scoring for Rural Borrowers

A local proof of concept that uses **synthetic financial activity only** to estimate repayment likelihood for borrowers with limited formal credit history. It demonstrates transaction processing, feature generation, a machine-learning score, human-readable explanations, and a Streamlit dashboard.

> This prototype is not a lending decision system. Scores are illustrative, must not be used to approve or deny credit, and require validation on suitable, consented, anonymized data before any real-world use. The generated borrower IDs and records are fictional.

For a plain-language explanation of every file and screening preparation, see [PROJECT_GUIDE.txt](./PROJECT_GUIDE.txt).

## Run locally

From this project directory, create and activate a virtual environment, install dependencies, and launch the dashboard:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
streamlit run .\app.py
```

## Project structure

```text
.
├── .gitignore
├── app.py                         # Streamlit dashboard
├── requirements.txt               # Prototype dependencies
├── README.md
├── credit_scoring/
│   ├── __init__.py
│   ├── data.py                     # Reproducible synthetic transactions and outcomes
│   ├── features.py                 # Borrower-level cash-flow and repayment features
│   └── model.py                    # Model training, evaluation, scores, explanations
└── tests/
    └── test_credit_scoring.py      # Focused data, feature, and model tests
```

## Data flow

Synthetic transactions and repayment history → validation and feature generation → random-forest repayment model → 300–850 illustrative score and sensitivity explanations → dashboard.

The model's holdout metrics are measured only against outcomes simulated by the same data generator. They are a software demonstration, not evidence of real-world predictive performance. Local explanations compare one borrower feature at a time with the synthetic portfolio median; they are illustrative sensitivity checks, not causal explanations or SHAP values.

To keep this proof of concept lightweight and easy to run, it uses scikit-learn's random forest rather than XGBoost, and model-sensitivity comparisons rather than SHAP. Neither the score nor its explanations are validated for real lending use.

## Generated features

- Average monthly income and its consistency
- Monthly deposit and withdrawal amounts
- Withdrawal-to-inflow ratio and transaction frequency
- Historical on-time repayment rate, payment coverage, and days late

The prototype does not collect names, contact details, location, caste, religion, gender, or other protected or identifying attributes. It does not make an automated lending decision.

The dashboard creates a visibly fictional demo name for display alongside each borrower ID. It is not part of the model input. The simulator's outcome weights and the 55% / 75% assessment cutoffs are hand-selected demonstration values, not standard credit-scoring or regulatory rules.

The borrower assessment tab includes three guided examples selected from the current synthetic sample and a monthly cash-flow chart. The examples are chosen by feature rankings for demonstration; they are not fixed borrower types or lending rules. The chart shows transaction inflows and outflows, not a bank balance.

## Tests

From this project directory:

```powershell
python -m unittest discover -s .\tests -v
```
