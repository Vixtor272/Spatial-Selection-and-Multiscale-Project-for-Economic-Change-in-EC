#!/usr/bin/env python3
"""
build_public_parish_month.py
============================
Write the public table that lets anyone run the decomposition without the SRI
sales extract, which is delivered on request and is not redistributed.

The table is exactly what the decomposition receives from the analysis table
(decomposition.monthly_table): one row per parish x month with

    cod_parr   DPA parish code (6 digits)
    year       calendar year
    mes_i      month (1-12)
    firms      registered active private companies in the parish that month
               (summed over CIIU sections)
    sales      their real sales that month, constant 2025 USD (V_VTX x IPC factor)

with one change: every parish-month with FEWER THAN 3 FIRMS is removed, so that
no row shows the sales of one or two identifiable companies (the usual
minimum-frequency rule of statistical disclosure control). No detail by
activity or taxpayer type is published.

The removed rows are 17 % of the parish-months but 0.03 % of the sales. Run on
this table, the headline window (population path, 2017 -> 2023, per year) gives

                              thesis (full table)   this table
    total change                    +0.0226           +0.0245
    selection                       -0.0270           -0.0249
    selection between provinces     -0.0227           -0.0219
    transmission                    +0.0496           +0.0494

The full numbers are in results/decomposition/*_public/.

Input   data/processed/firm_revenue_enriched_clean.parquet  (build_firm_revenue.py)
        data/raw/IPC_Ecuador.csv
Output  data/public/parish_month_panel_min3firms.csv

Run, after build_firm_revenue:
  python -m ecuador_price.build_db.build_public_parish_month
"""
from ecuador_price import decomposition as dec
from ecuador_price import paths

MIN_FIRMS = 3


def main():
    monthly = dec.monthly_table(dec.load_real_panel())
    public = monthly[monthly["firms"] >= MIN_FIRMS]
    paths.PUBLIC.mkdir(parents=True, exist_ok=True)
    public[["cod_parr", "year", "mes_i", "firms", "sales"]].to_csv(
        paths.PUBLIC_PARISH_MONTH_CSV, index=False)

    removed = len(monthly) - len(public)
    print(f"parish-months: {len(monthly):,}; removed (< {MIN_FIRMS} firms): {removed:,} "
          f"({removed / len(monthly):.1%} of rows, "
          f"{1 - public['sales'].sum() / monthly['sales'].sum():.2%} of sales)")
    print(f"parishes: {monthly['cod_parr'].nunique():,} -> {public['cod_parr'].nunique():,}")
    print(f"saved -> {paths.PUBLIC_PARISH_MONTH_CSV}")


if __name__ == "__main__":
    main()
