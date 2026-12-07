"""Backend checks against the real pipeline outputs (skipped until `snakemake --cores 1` has run)."""
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from demo.api import create_app
from demo.export_frontend import INPUTS
from demo.names import EXAMPLES, generated_name

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demo/frontend/data"
N = 15170
EXPECTED_TC = {74: 89.9, 2014: 131.0, 7176: 38.4}  # YBCO, Hg-1223, MgB2

HAVE_PIPELINE = all((ROOT / p).exists() for p in [*INPUTS, "demo/frontend/data/materials.json"])


@pytest.fixture(scope="module")
def pipeline_outputs():
    if not HAVE_PIPELINE:
        pytest.skip("pipeline outputs missing: run `snakemake --cores 1`")


def test_generated_name():
    assert generated_name({"Fe": 1, "Se": 1}) == "iron selenide"
    assert generated_name(["Cu", "O"]) == "copper oxide"
    assert generated_name(["Nb"]) == "niobium"
    assert generated_name(["Mg", "B"]) == "magnesium boride"


@pytest.fixture(scope="module")
def compact(pipeline_outputs):
    return json.loads((DATA / "materials.json").read_text())


@pytest.fixture(scope="module")
def full(pipeline_outputs):
    return json.loads((ROOT / "demo/out/materials.json").read_text())["materials"]


@pytest.fixture(scope="module")
def summary(pipeline_outputs):
    return json.loads((DATA / "summary.json").read_text())


@pytest.fixture(scope="module")
def client(pipeline_outputs):
    return TestClient(create_app())


def test_compact_arrays_have_every_material(compact):
    assert all(len(compact[k]) == N for k in ("f", "c", "t", "pf", "pn", "x", "y"))
    assert (DATA / "materials.json").stat().st_size < 800_000


def test_compact_ids_align_with_full_records(compact, full):
    assert len(full) == N
    for i in range(N):
        assert compact["f"][i] == full[i]["formula"]
        assert compact["c"][i] == full[i]["cluster"]
        assert abs(compact["t"][i] - full[i]["tc_real"]) <= 0.1 + 1e-9
    assert all(full[int(i)]["name"] for i in compact["n"])


def test_summary_matches_sources(summary):
    sc = pd.read_csv(ROOT / "demo/out/scenarios.csv")
    st = pd.read_csv(ROOT / "demo/out/strata.csv")
    cp = pd.read_csv(ROOT / "results/stats/cluster_tc_profile.csv").set_index("cluster")
    cs = pd.read_csv(ROOT / "results/cluster/cluster_stability.csv").set_index("cluster")
    ss = pd.read_csv(ROOT / "results/cluster/stability_summary.csv").set_index("variant")
    tt = pd.read_csv(ROOT / "results/stats/tests_table.csv").set_index("test")
    pca = json.loads((ROOT / "results/preprocess/pca_info.json").read_text())

    def row(data, split, model):
        return sc[(sc.data == data) & (sc.split == split) & (sc.model == model)].iloc[0]

    assert summary["familiar"]["r2"] == pytest.approx(row("cleaned", "random", "gradient_boosting").r2, abs=1e-3)
    assert summary["new_family"]["mae_K"] == pytest.approx(
        row("cleaned", "leave_cluster_out", "gradient_boosting").mae_K, abs=1e-3)
    assert summary["baseline_element_count"]["r2"] == pytest.approx(
        row("cleaned", "random", "element_count_baseline").r2, abs=1e-3)
    for split in ("random", "leave_cluster_out"):
        for model, v in summary["models"][split].items():
            assert v["r2"] == pytest.approx(row("cleaned", split, model).r2, abs=1e-3)
    assert summary["leakage"]["raw_random"]["test_rows_with_training_twin"] == pytest.approx(
        row("raw", "random", "gradient_boosting").test_rows_with_training_twin, abs=1e-3)
    assert summary["leakage"]["raw_grouped"]["r2"] == pytest.approx(row("raw", "grouped", "gradient_boosting").r2, abs=1e-3)
    gb = st[st.model == "gradient_boosting"].set_index("stratum")
    for s in summary["strata"]:
        r = gb.loc[str(s["stratum"])] if str(s["stratum"]) in gb.index else gb.loc[s["stratum"]]
        assert (s["n"], s["r2"], s["tc_std"]) == (r.n, pytest.approx(r.r2, abs=1e-3), pytest.approx(r.tc_std_K, abs=1e-3))
    for c in summary["clusters"]:
        assert c["median_tc"] == pytest.approx(cp.loc[c["cluster"], "median_tc"], abs=1e-3)
        assert c["n"] == cp.loc[c["cluster"], "n"]
    assert summary["stability"]["bootstrap"] == pytest.approx(ss.loc["bootstrap", "mean"], abs=1e-3)
    assert summary["stability"]["null_bootstrap"] == pytest.approx(ss.loc["null_bootstrap", "mean"], abs=1e-3)
    for c in summary["stability"]["clusters"]:
        assert c["beats_null"] == bool(cs.loc[c["cluster"], "beats_null"])
    assert summary["tc_effect"]["kruskal_wallis"] == pytest.approx(
        tt.loc["Kruskal-Wallis (not stratified)", "effect_size"], abs=1e-3)
    assert summary["tc_effect"]["stratified_permutation"] == pytest.approx(
        tt.loc["stratified permutation (within element count)", "effect_size"], abs=1e-3)
    assert summary["pca"]["n_components"] == pca["n_components"]
    assert summary["cleaning"]["n_cleaned"] == N
    assert any("CC BY 4.0" in s for s in summary["sources"])


def test_curated_examples_resolve(full):
    examples = json.loads((DATA / "examples.json").read_text())
    assert [e["id"] for e in examples] == [e[0] for e in EXAMPLES]
    for e in EXAMPLES:
        assert full[e[0]]["formula"] == e[1]
    for i, tc in EXPECTED_TC.items():
        assert full[i]["tc_real"] == pytest.approx(tc, abs=0.1)


def test_endpoints_ok(client):
    for url in ("/summary", "/examples", "/materials?q=ybco", "/materials/74", "/map", "/", "/support.js",
                "/data/materials.json"):
        assert client.get(url).status_code == 200, url


def test_search_ranks_curated_first_and_hides_answers(client):
    items = client.get("/materials?q=ybco").json()["items"]
    assert items[0]["id"] == 74
    for q in ("ybco", "iron selenide", "cu"):
        for item in client.get("/materials", params={"q": q}).json()["items"]:
            assert not {"tc_real", "pred_familiar", "pred_new_family"} & item.keys()
    assert 12726 in [i["id"] for i in client.get("/materials?q=iron selenide").json()["items"]]


def test_material_detail_has_name_and_pca(client):
    m = client.get("/materials/74").json()
    assert m["name"].startswith("YBCO") and isinstance(m["pc1"], float) and isinstance(m["pc2"], float)


def test_map_is_compact_and_cacheable(client):
    r = client.get("/map")
    assert set(r.json()) == {"x", "y", "c"} and len(r.json()["x"]) == N
    again = client.get("/map", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304
