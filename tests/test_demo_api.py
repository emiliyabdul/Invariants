import json

import pytest
from fastapi.testclient import TestClient

from demo.api import create_app


def _m(i, formula, elements, cluster, n=None, name=None):
    return {"id": i, "formula": formula, "name": name, "formulas": [formula], "elements": elements,
            "n_elements": n or len(elements), "cluster": cluster, "tc_real": 10.0 + i,
            "tc_measurements": [10.0 + i], "pred_familiar": 11.0, "pred_new_family": 30.0,
            "error_familiar": 1.0, "error_new_family": 20.0}


@pytest.fixture
def client(tmp_path):
    mats = [_m(0, "Ba2Cu3O7", {"Ba": 2, "Cu": 3, "O": 7}, 4, name="YBCO, yttrium barium copper oxide"), _m(1, "MgB2", {"Mg": 1, "B": 2}, 2, name="magnesium diboride"),
            _m(2, "CuO", {"Cu": 1, "O": 1}, 2), _m(3, "Nb3Sn", {"Nb": 3, "Sn": 1}, 0)]
    path = tmp_path / "materials.json"
    path.write_text(json.dumps({"summary": {"model": "toy"}, "materials": mats}))
    return TestClient(create_app(path, frontend_dir=tmp_path))


def test_summary_and_elements(client):
    assert client.get("/summary").json() == {"model": "toy"}
    assert client.get("/elements").json()["Cu"] == 2


def test_search_by_formula_is_case_insensitive(client):
    r = client.get("/materials", params={"q": "mgb"}).json()
    assert r["total"] == 1 and r["items"][0]["formula"] == "MgB2"


def test_element_filter_is_and_not_or(client):
    r = client.get("/materials", params={"elements": "Cu,O"}).json()
    assert {i["id"] for i in r["items"]} == {0, 2}
    assert client.get("/materials", params={"elements": "Cu,Mg"}).json()["total"] == 0


def test_unknown_element_is_rejected(client):
    assert client.get("/materials", params={"elements": "Xx"}).status_code == 422


def test_cluster_and_n_elements_filters(client):
    assert client.get("/materials", params={"cluster": 2}).json()["total"] == 2
    assert client.get("/materials", params={"n_elements": 3}).json()["total"] == 1


def test_search_does_not_leak_tc_or_predictions(client):
    item = client.get("/materials").json()["items"][0]
    assert set(item) == {"id", "formula", "name", "n_elements", "cluster"}


def test_limit_offset_and_bounds(client):
    r = client.get("/materials", params={"limit": 2, "offset": 3}).json()
    assert r["total"] == 4 and len(r["items"]) == 1
    assert client.get("/materials", params={"limit": 0}).status_code == 422
    assert client.get("/materials", params={"limit": 201}).status_code == 422
    assert client.get("/materials", params={"offset": -1}).status_code == 422


def test_material_detail_and_404(client):
    m = client.get("/materials/1").json()
    assert m["tc_real"] == 11.0 and m["pred_new_family"] == 30.0
    assert client.get("/materials/99").status_code == 404


def test_random_route_not_shadowed_by_id(client):
    r = client.get("/materials/random")
    assert r.status_code == 200 and "tc_real" in r.json()


def test_search_by_curated_name(client):
    assert [i["id"] for i in client.get("/materials", params={"q": "ybco"}).json()["items"]] == [0]
    assert [i["id"] for i in client.get("/materials", params={"q": "diboride"}).json()["items"]] == [1]


def test_search_by_element_names(client):
    ids = lambda q: {i["id"] for i in client.get("/materials", params={"q": q}).json()["items"]}
    assert ids("copper oxide") == {0, 2}
    assert ids("magnesium boron") == {1}
    assert ids("copper, oxygen") == {0, 2}


def test_element_name_results_list_simpler_materials_first(client):
    items = client.get("/materials", params={"q": "copper"}).json()["items"]
    assert [i["n_elements"] for i in items] == sorted(i["n_elements"] for i in items)
