# Demo API

## Run the demo

```bash
snakemake --cores 1                           # raw data -> demo/frontend/data/*.json (needs data/raw/train.csv)
uvicorn demo.api:app                          # demo at http://127.0.0.1:8000/, docs at /docs
docker compose up --build                     # or: the same, built from raw data inside the image
```

Step by step setup (from the repo root; the `src.*` imports need `-m`):

```bash
pip install -r demo/requirements.txt          # fastapi, uvicorn, httpx
python -m src.load_clean && python -m src.eda && python -m src.preprocess && python -m src.cluster
python -m demo.regression                     # out-of-fold predictions -> demo/out/
python -m demo.export                         # downloads unique_m.csv (formulas), writes materials.json
uvicorn demo.api:app --reload                 # http://127.0.0.1:8000/docs
```

Every prediction is out-of-fold: the model never saw that material. No model runs per request.

| Endpoint | Returns |
|---|---|
| `GET /` | the demo page (`demo/frontend/`); `/support.js` and `/data/*.json` are served beside it |
| `GET /summary` | `frontend/data/summary.json`: `familiar`, `new_family`, `baseline_element_count` (R², MAE K), `models` (random and leave-cluster-out), `leakage`, `strata`, `clusters`, `stability`, `tc_effect`, `pca`, `cleaning`, `sources` |
| `GET /examples` | curated well-known superconductors `[{id, short, long}]` |
| `GET /map` | `{x, y, c}`: PC1, PC2 and cluster arrays for the scatter. Gzip, `ETag`, 304 on `If-None-Match` |
| `GET /elements` | `{symbol: number of materials}`, for a periodic-table panel |
| `GET /materials?q=&elements=Cu,O&n_elements=&cluster=&limit=50&offset=0` | `{total, items:[{id, formula, n_elements, cluster}]}`. `q` matches formulas and names (curated and generated, case-insensitive, e.g. `ybco`, `iron selenide`); curated-name matches rank first, then shorter formulas. `elements` is AND. Tc and predictions are left out on purpose, so the UI controls the reveal |
| `GET /materials/{id}` | full record plus `pc1`, `pc2` (404 if unknown) |
| `GET /materials/random` | full record of a random material |

Full record fields:

| Field | Meaning |
|---|---|
| `name` | curated or element name, `null` if none (the frontend generates one from the formula) |
| `pc1`, `pc2` | PCA coordinates (`results/data/X_pca.npy`), detail endpoints only |
| `id` | row in the cleaned data (0–15169), stable between runs |
| `formula`, `formulas` | display formula and every formula that shares these features |
| `elements` | `{symbol: amount}` |
| `n_elements`, `cluster` | element count; k-means cluster C0–C4 (k=5) |
| `tc_real` | median of the measured Tc values (K), the value the model is scored against |
| `tc_measurements` | every raw measurement (K); real Tc is a spread, not one number |
| `pred_familiar` | model trained on random 80% of materials |
| `pred_new_family` | model trained with this material's whole cluster held out |
| `error_*` | prediction − `tc_real` (K); positive = overestimate |

Formulas come from the original UCI release (`unique_m.csv`, CC BY 4.0); `demo.formulas.verify_alignment`
checks it matches `train.csv` row by row before any name is attached.
