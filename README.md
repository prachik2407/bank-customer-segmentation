# Bank Customer Segmentation for Targeted Marketing

Interactive portfolio project using Python, Streamlit and Scikit-learn.

## Features
- CSV upload and input validation
- 1,200-row synthetic sample dataset
- StandardScaler preprocessing
- K-Means clustering and silhouette score
- PCA visualization
- Segment profiles and illustrative marketing recommendations
- Customer assignment, profile and trained-model downloads

## Run locally (Windows PowerShell)

```powershell
cd path\to\Bank_Customer_Segmentation_Full_Project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```
Then install requirements and run `streamlit run app.py`.

The app opens at http://localhost:8501.

## Input CSV columns
`customer_id`, `age`, `annual_income`, `spending_score`, `account_balance`,
`transactions_per_month`, `tenure_years`.

A sample CSV is in `data/sample_bank_customers.csv`. The app uses synthetic demo data by default.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository named `bank-customer-segmentation`.
2. Upload the contents of this project folder to the repository root.
3. Sign in to Streamlit Community Cloud with GitHub.
4. Select **Create app**, choose your repository and branch.
5. Set the main file path to `app.py`, then deploy.
6. Test the public URL. Do not upload private customer data or `.venv`.

## Resume bullets (use only after testing; mention deployment only once live)
**Bank Customer Segmentation for Targeted Marketing | Python, Scikit-learn, K-Means, PCA, Streamlit**
- Built an interactive ML application to segment banking customers using demographic and behavioural features with K-Means clustering.
- Applied feature standardization and PCA for cluster visualization; evaluated cluster separation using the silhouette score.
- Generated segment profiles and rule-based campaign suggestions, with CSV export for customer assignments and segment summaries.

## Responsible-use note
The included dataset is synthetic and for demonstration only. Do not upload real personal or confidential banking data to a public app. Real use requires authorization, privacy safeguards, fairness review and validation.
