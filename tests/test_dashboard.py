"""Optional full replay check. Runs only when local artifacts are available."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from raileta import read_metrics
from raileta.features import CHANGE_BASELINE


@pytest.mark.skipif(
    not Path("data/processed/coordinates.parquet").exists()
    or not Path("models/metadata.json").exists(),
    reason="Requires local replay and map files",
)
def test_pages():
    view = AppTest.from_file("app/dashboard.py", default_timeout=90).run()
    assert not view.exception and not view.error
    assert view.metric
    current = view.metric[0].value
    view.button[2].click().run()
    assert view.metric[0].value != current
    assert not view.exception
    for option in view.sidebar.radio[0].options[1:]:
        view.sidebar.radio[0].set_value(option).run()
        assert not view.error and not view.exception
        assert view.title[0].value == option
        if option == "Model performance":
            rows = view.dataframe[0].value.set_index("Forecast")
            expected = read_metrics()["baselines"][CHANGE_BASELINE]
            assert rows.loc[CHANGE_BASELINE, "MAE (min)"] == expected["mae"]
