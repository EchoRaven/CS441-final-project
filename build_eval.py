"""Build eval_realworld.csv from the assistant's collected Trustpilot reviews.

Renames the collected columns to the schema 02_eval_realworld.py expects, and
applies a conservative, documented fix to the 6 rows the assistant flagged
where the recorded monthly fee is not supported by the audited note substring:

  - the one row whose own note says "~$85 per month" -> fill 85 (supported)
  - the other 5 unverifiable fees -> blank (median-imputed downstream), since
    the source pages are WAF-blocked and the numbers can't be re-checked.

Everything else is kept exactly as collected. Run from the project dir:
    python3 build_eval.py /path/to/broadband_reviews_33.csv
"""
import sys
import pandas as pd

src = sys.argv[1]
df = pd.read_csv(src)

df = df.rename(columns={
    "url": "source_url",
    "monthly_fee_usd": "MonthlyCharges",
    "contract": "Contract",
    "internet_service": "InternetService",
    "tech_support": "TechSupport",
    "churn": "Churn",
    "note": "notes",
})

FILL_85 = "6ad8032d9486ddd8987c8ef0"   # note: "approximately $85 per month"
BLANK = {                              # monthly fee not verifiable from the note
    "6afe8b609bc6ca970cdc031f",        # note shows $45, field had 90 (conflict)
    "6ae4e143c94b82ba4f5dca2f",        # no amount in note (had 95)
    "6744b576c585ba63b6152fc4",        # no amount in note (had 10)
    "6af36a3fdff60618543d667c",        # no amount in note (had 100)
    "6af2001709abf860885b0385",        # no amount in note (had 180)
}


def fid(u):
    return str(u).rstrip("/").rsplit("/", 1)[-1]


for i, row in df.iterrows():
    k = fid(row["source_url"])
    if k == FILL_85:
        df.at[i, "MonthlyCharges"] = 85
    elif k in BLANK:
        df.at[i, "MonthlyCharges"] = ""

cols = ["source_url", "tenure_months", "MonthlyCharges", "Contract",
        "InternetService", "TechSupport", "Churn", "notes"]
df = df[cols]
df.to_csv("eval_realworld.csv", index=False)

fee = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
ten = pd.to_numeric(df["tenure_months"], errors="coerce")
print(f"wrote eval_realworld.csv: {len(df)} rows")
print("churn:", df["Churn"].value_counts().to_dict())
print(f"MonthlyCharges present: {int(fee.notna().sum())} / {len(df)}")
print(f"tenure present: {int(ten.notna().sum())} / {len(df)}; "
      f"max tenure = {ten.max():.0f} months ({ten.max()/12:.0f} yrs)")
print(f"tenure > 72mo (beyond training max): {int((ten > 72).sum())} rows")
print(f"InternetService:", df["InternetService"].value_counts().to_dict())
