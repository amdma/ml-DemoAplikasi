"""Cleaning + RFM persis seperti notebook. Pakai: python scripts/prepare_online_retail.py Online_Retail.xlsx"""
import sys
from pathlib import Path

import pandas as pd

df = pd.read_excel(sys.argv[1])
df = df.dropna(subset=["CustomerID"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].drop_duplicates()
df["TotalHarga"] = df["Quantity"] * df["UnitPrice"]
acuan = df["InvoiceDate"].max() + pd.Timedelta(days=1)
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (acuan - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalHarga", "sum"))
rfm.index = rfm.index.astype(int)
out = Path(__file__).resolve().parent.parent / "datasets" / "online_retail_rfm.csv"
rfm.to_csv(out)
print(f"{len(df)} baris bersih, {len(rfm)} pelanggan -> {out}")
