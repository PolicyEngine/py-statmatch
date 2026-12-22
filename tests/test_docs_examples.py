"""Every Python example in the README and docs runs.

Each page's examples run in order, in one namespace, as a reader would run them.
Names that the pages leave to the reader, such as ``donors``, are defined below;
functions are not, so a page must import what it calls.
"""

import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from statmatch import frechet_bounds_cat

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
NUMBERS = [
    *("age", "income", "education", "satisfaction", "rating", "job_satisfaction"),
    *("health_score", "var1", "var2", "var3", "weight"),
]
CATEGORIES = [
    *("region", "sex", "age_group", "spending", "category", "category1", "category2"),
    *("response", "x1", "x2"),
]


def _survey(n, seed):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(50, 5, (n, len(NUMBERS))), columns=NUMBERS)
    for name in CATEGORIES:
        data[name] = pd.Categorical(rng.choice(["a", "b"], n), categories=["a", "b"])
    return data


def _names():
    """What the examples take as given."""
    a, b = _survey(80, 0), _survey(90, 1)
    x, y, z = "region", "sex", "category"
    tables = dict(
        table_x=a[x].value_counts().sort_index(),
        table_xy=pd.crosstab(a[x], a[y]),
        table_xz=pd.crosstab(b[x], b[z]),
    )
    # One page matches on x1 and x2, and makes its own donors for that.
    return dict(
        recipients=a.assign(x1=a["var1"], x2=a["var2"]),
        donors=b,
        df=a,
        df1=a[["age", "income"]],
        df2=b[["age", "income"]],
        data_x=a[["age", "income"]],
        data_y=b[["age", "income"]],
        df_a=a,
        df_b=b,
        survey_a=a.assign(education=a["response"]),
        survey_b=b,
        counts_a=a[x].value_counts(),
        counts_b=b[x].value_counts(),
        table=tables["table_xy"],
        bounds_result=frechet_bounds_cat(*tables.values()),
        **tables,
    )


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
@pytest.mark.filterwarnings("ignore")
def test_examples_run(page, tmp_path, monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    names = _names()
    names["donors"].to_csv("donors.csv")
    names["recipients"].to_csv("recipients.csv")
    for block in BLOCK.findall(page.read_text(encoding="utf-8")):
        exec(compile(block, page.name, "exec"), names)
    if page.stem == "README":  # its diagnostics describe a match that found donors
        assert np.isfinite(names["balance"].select_dtypes("number")).all(axis=None)
    plt.close("all")


def test_the_pages_have_examples():
    found = {p.stem: len(BLOCK.findall(p.read_text(encoding="utf-8"))) for p in PAGES}
    assert found["README"] >= 4 and found["api-reference"] >= 21
