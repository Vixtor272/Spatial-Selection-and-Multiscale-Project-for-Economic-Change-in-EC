"""The public parish x month table (data/public/, small cells suppressed) is in
the repository, so this test always runs: it recomputes the 2017 -> 2023 window
from that table and compares it with results/decomposition/*_public/, and checks
that the thesis's qualitative findings survive the suppression."""
import pandas as pd
import pytest

from ecuador_price import decomposition as dec
from ecuador_price import paths

RUN = paths.ROOT / "results" / "decomposition"
STORED_PUBLIC = RUN / "yearly_consecutive_2017_2023_public" / "decomposition_summary.csv"
STORED_THESIS = RUN / "yearly_consecutive_2017_2023" / "decomposition_summary.csv"
TERMS = ["delta_trait_per_year", "selection_total", "sel_between_provinces",
         "sel_canton_within_province", "sel_parish_within_canton", "transmission"]


def test_public_table_has_no_small_cells():
    monthly = dec.load_public_monthly()
    assert monthly["firms"].min() >= 3
    assert list(monthly.columns) == ["cod_parr", "year", "mes_i", "firms", "sales"]


def test_public_table_reproduces_the_stored_public_run():
    monthly = dec.load_public_monthly()
    pp = dec.parish_period_table(monthly, "yearly")
    valid = dec.annual_valid_cells(monthly)
    results = dec.run_window(pp, valid, "2017_to_2023", (2017, 1), (2023, 1), "yearly")
    new = pd.DataFrame(dec.national_summary_rows(
        results, "2017_to_2023", (2017, 1), (2023, 1), "headline", "yearly")).set_index("path")

    stored = pd.read_csv(STORED_PUBLIC)
    stored = stored[stored["window"] == "2017_to_2023"].set_index("path")
    for path in ["pop", "inc", "den"]:
        for term in TERMS:
            assert new.loc[path, term] == pytest.approx(stored.loc[path, term], abs=1e-12), (path, term)


def test_public_run_keeps_the_signs_of_the_thesis():
    """Every window and path: selection and transmission have the same sign as in
    the thesis, and the headline selection is still mostly between provinces."""
    thesis = pd.read_csv(STORED_THESIS).set_index(["window", "path"])
    public = pd.read_csv(STORED_PUBLIC).set_index(["window", "path"])
    for term in ["selection_total", "transmission"]:
        assert ((thesis[term] > 0) == (public.loc[thesis.index, term] > 0)).all(), term
    assert public.loc[("2017_to_2023", "pop"), "share_between_provinces"] > 0.5
