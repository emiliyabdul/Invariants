"""Demo API and frontend server. Serves precomputed out-of-fold predictions.

Run:  uvicorn demo.api:app --reload      (opens the demo at http://127.0.0.1:8000/)
No model is trained or loaded per request, so a prediction is always one the model made
without having seen that material. /materials search results omit Tc and predictions on
purpose: only GET /materials/{id} returns them, so the frontend decides when to reveal.
"""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from demo.names import formula_elements, generated_name, query_elements

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "demo/out/materials.json"
DEFAULT_FRONTEND = Path(os.environ.get("INVARIANTS_FRONTEND", ROOT / "demo/frontend"))
DEFAULT_PCA = ROOT / "results/data/X_pca.npy"
PAGE = "Invariants Demo v2.dc.html"
LIGHT = ("id", "formula", "name", "n_elements", "cluster")
LOCALHOST = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def _norm(text):
    return text.translate(SUBSCRIPTS).lower()


def _read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def create_app(data_path=DEFAULT_DATA, frontend_dir=DEFAULT_FRONTEND, pca_path=DEFAULT_PCA):
    doc = json.loads(Path(data_path).read_text())
    materials = doc["materials"]
    by_id = {m["id"]: m for m in materials}
    frontend = Path(frontend_dir)
    summary_doc = _read_json(frontend / "data/summary.json") or doc["summary"]
    examples = _read_json(frontend / "data/examples.json") or []
    compact = _read_json(frontend / "data/materials.json")

    pca = None  # PC1/PC2 per material; ignored unless it lines up row for row
    if Path(pca_path).exists():
        arr = np.load(pca_path, mmap_mode="r")
        if arr.shape[0] == len(materials):
            pca = arr[:, :2].astype(float)

    element_counts = {}
    for m in materials:
        for sym in m["elements"]:
            element_counts[sym] = element_counts.get(sym, 0) + 1

    # lowercase search text per material: curated part (names, example labels) and the rest
    example_text = {e["id"]: f'{e["short"]} {e["long"]}' for e in examples}
    curated_hay, hay = {}, {}
    for m in materials:
        curated = _norm(" ".join(filter(None, (m.get("name"), example_text.get(m["id"])))))
        rest = " ".join([generated_name(formula_elements(m["formula"]))] + m["formulas"])
        curated_hay[m["id"]], hay[m["id"]] = curated, f"{curated} {_norm(rest)}"

    map_body = map_etag = None
    if compact:
        map_body = json.dumps({k: compact[k] for k in ("x", "y", "c")}, separators=(",", ":")).encode()
        map_etag = '"' + hashlib.sha256(map_body).hexdigest()[:32] + '"'

    app = FastAPI(title="Invariants demo API")
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(CORSMiddleware, allow_origin_regex=LOCALHOST, allow_methods=["GET"], allow_headers=["*"])

    @app.get("/", include_in_schema=False)
    def index():
        page = frontend / PAGE
        return FileResponse(page if page.exists() else ROOT / "demo/index.html")

    @app.get("/support.js", include_in_schema=False)
    def support_js():
        path = frontend / "support.js"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="text/javascript")

    @app.get("/summary")
    def summary():
        return summary_doc

    @app.get("/examples")
    def get_examples():
        return examples

    @app.get("/elements")
    def elements():
        return dict(sorted(element_counts.items()))

    @app.get("/map")
    def scatter(request: Request):
        if map_body is None:
            raise HTTPException(404, "frontend/data/materials.json missing: run snakemake rule demo_export_frontend")
        headers = {"ETag": map_etag, "Cache-Control": "public, max-age=3600"}
        if request.headers.get("if-none-match") == map_etag:
            return Response(status_code=304, headers=headers)
        return Response(map_body, media_type="application/json", headers=headers)

    @app.get("/materials")
    def search(q: str = "", elements: str = "", n_elements: int | None = Query(None, ge=1),
               cluster: int | None = Query(None, ge=0), limit: int = Query(50, ge=1, le=200),
               offset: int = Query(0, ge=0)):
        need = {e.strip() for e in elements.split(",") if e.strip()}
        unknown = need - element_counts.keys()
        if unknown:
            raise HTTPException(422, f"unknown element(s): {sorted(unknown)}")
        q = _norm(q.strip())
        by_words = query_elements(q)  # "copper oxide" -> {Cu, O}; a name beats a formula substring
        if by_words:
            need = need | by_words
            q = ""
        hits = [m for m in materials
                if (not q or q in hay[m["id"]])
                and need <= m["elements"].keys()  # AND: every requested element must be present
                and (n_elements is None or m["n_elements"] == n_elements)
                and (cluster is None or m["cluster"] == cluster)]
        if by_words:
            hits.sort(key=lambda m: m["n_elements"])  # "niobium" lists pure niobium before its compounds
        elif q:  # curated-name matches first, then shorter formulas
            hits.sort(key=lambda m: (q not in curated_hay[m["id"]], len(m["formula"]), m["id"]))
        return {"total": len(hits), "items": [{k: m[k] for k in LIGHT} for m in hits[offset:offset + limit]]}

    def detail(m):
        out = dict(m)
        out["pc1"], out["pc2"] = (float(pca[m["id"], 0]), float(pca[m["id"], 1])) if pca is not None else (None, None)
        return out

    @app.get("/materials/random")  # declared before /{material_id} so "random" is not parsed as an id
    def random_material():
        return detail(random.choice(materials))

    @app.get("/materials/{material_id}")
    def material(material_id: int):
        if material_id not in by_id:
            raise HTTPException(404, f"no material with id {material_id}")
        return detail(by_id[material_id])

    if (frontend / "data").is_dir():  # last, so it cannot shadow the routes above
        app.mount("/data", StaticFiles(directory=frontend / "data"), name="data")

    return app


app = create_app() if DEFAULT_DATA.exists() else None
