# Batik Demand Forecasting API

FastAPI ML service that forecasts monthly batik motif demand for the next three months using an ensemble of five Keras LSTM models. Dependencies and the virtual environment are managed with `uv`, and the service is deployed to Modal.

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-ready-009688?logo=fastapi&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CPU-FF6F00?logo=tensorflow&logoColor=white)
![Modal](https://img.shields.io/badge/deploy-Modal-7FEE64)
![uv](https://img.shields.io/badge/managed%20with-uv-6E56CF)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=000000)

## Problem

- **Users:** the admin of Galeri Batik Tasik Deden, who records orders and plans production. The owner reads the dashboard and its summary when deciding what to produce.
- **Before this solution:** every order was written by hand in a book. Which motifs sell most and how many pieces next month might need depended on the admin's memory, so stock and dye were planned by guessing.
- **What the model does:** it learns the monthly order quantity per motif and estimates the next 1–3 months with a lower and upper bound. The back-end shows the result as the forecast chart on the dashboard and passes it to the AI summary, so the admin can plan with a range instead of a guess.

## Features

- Monthly demand forecast for the next 3 months for a single batik motif
- Supported motifs: `Melati`, `Ondel`, `Sasiko`, `Truntum`
- Ensemble of 5 LSTM models (one per training seed) with lower and upper prediction bounds
- History (last 6 monthly quantities) supplied per request, so no database is required
- Models preloaded at application startup and injected through FastAPI dependency injection
- Request validation with clear `422` responses for invalid payloads

## Tech Stack

- Python 3.12
- FastAPI
- TensorFlow-CPU / Keras
- NumPy
- pydantic-settings
- uv
- Modal (deployment)
- pytest / ruff (development)

## Project Structure

```text
app/
  api/
    api.py                 # Single router registration point
    deps.py                # Lazy model/service singletons and startup preload
    routers/
      batik_demand.py      # Prediction route
      health.py            # Health check route
  core/
    config.py              # pydantic-settings configuration
    logging.py             # Logging setup
  ml/
    artifacts/             # Committed model artifacts (.keras, metadata)
    batik_demand_model.py  # Model loading, feature building, forecasting
  schemas/
    batik_demand_requests.py
    batik_demand_responses.py
    health.py
  services/
    batik_demand_service.py
    prediction_formatters.py
  main.py                  # FastAPI app factory, CORS, lifespan
tests/
  test_batik_demand.py
  test_health.py
modal_app.py               # Modal deployment definition
pyproject.toml
uv.lock
```

`app/api/api.py` is the only place where routers are registered; `main.py` includes it once. Model artifacts in `app/ml/artifacts/` are committed binaries and loaded from `settings.ml_artifacts_dir`.

## Quick Start

Requirements: Python 3.12+ and `uv`.

```bash
uv sync
uv run uvicorn app.main:app --reload
```

Open:

- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/health`

## Configuration

Settings live in `app/core/config.py` and can be overridden with environment variables prefixed with `APP_`, either in a local `.env` file or through the deployment platform. See `.env.example` for the reference file.

| Variable | Default | Description |
| --- | --- | --- |
| `APP_APP_NAME` | `Batik Demand Forecasting API` | API title shown in docs |
| `APP_APP_DESCRIPTION` | `API for batik motif demand forecasting` | API description shown in docs |
| `APP_ENVIRONMENT` | `local` | One of `local`, `test`, `production` |
| `APP_DEBUG` | `false` | FastAPI debug mode |
| `APP_LOG_LEVEL` | `info` | One of `debug`, `info`, `warning`, `error`, `critical` |
| `APP_API_V1_PREFIX` | `/api/v1` | Prefix for versioned routes |
| `APP_ML_ARTIFACTS_DIR` | `app/ml/artifacts` | Directory containing model artifacts |
| `APP_CORS_ORIGINS` | localhost/127.0.0.1 origins for ports 3000 and 5173 | JSON list of allowed CORS origins |

Example `.env`:

```env
APP_ENVIRONMENT=local
APP_DEBUG=false
APP_LOG_LEVEL=info
```

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/predict` | Predict demand for the next 3 months for one motif |
| `GET` | `/health` | Health check (`{"status": "ok"}`); outside `/api/v1` |
| `GET` | `/` | Redirects to `/docs` |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Built-in FastAPI documentation |

### `POST /api/v1/predict`

Request body:

```json
{
  "motif_name": "Melati",
  "last_quantities": [100, 102, 101, 99, 103, 100],
  "last_month": "2026-11"
}
```

- `motif_name`: one of `Melati`, `Ondel`, `Sasiko`, `Truntum`
- `last_quantities`: exactly 6 consecutive monthly order quantities (oldest to newest), each `>= 0`
- `last_month`: month of the last entry in `YYYY-MM` format; forecasts must fall within the supported calendar range

Response:

```json
{
  "motif_name": "Melati",
  "last_month": "2026-11",
  "predictions": [
    {
      "month": "2026-12",
      "forecast": 75,
      "lower_bound": 62,
      "upper_bound": 87
    },
    {
      "month": "2027-01",
      "forecast": 74,
      "lower_bound": 63,
      "upper_bound": 85
    },
    {
      "month": "2027-02",
      "forecast": 121,
      "lower_bound": 111,
      "upper_bound": 131
    }
  ]
}
```

## How It Works

1. The 6 submitted quantities are scaled using the scaler stored in `model_metadata.json`.
2. A `(6, 11)` window is built for every step: scaled demand, 6 calendar features (`month_sin`, `month_cos`, `ramadan_days`, `is_eid_month`, `months_to_eid`, `is_batik_day_month`), and 4 motif one-hot columns.
3. Each of the 5 seed models forecasts recursively for 3 months; the 5 predictions are averaged per month.
4. Forecasts are unscaled, expanded with the per-motif/per-horizon error margin into `lower_bound` and `upper_bound`, floored at `0`, and rounded to integers.

## Data

- **Dataset:** `batik_demand_240.csv`, prepared with the Data Science team: 240 rows = 60 months (December 2021 to November 2026) × 4 motifs (`Melati`, `Ondel`, `Sasiko`, `Truntum`), columns `month`, `motif_name`, `order_quantity`.
- **Real vs. dummy:** only the June 2026 rows come from the shop's real order notes, and that month is an incomplete sample. The other 236 rows are dummy data made by the team based on the pattern of the real notes. The metrics below are therefore a pipeline test, not the accuracy on the shop's real sales.

## Preprocessing

Done in the training notebook ([Colab: `forecasting_lstm_gru_v1.ipynb`](https://colab.research.google.com/drive/1H7nbbAVmsQsnkS2xC3RAQw7rTtRJbm_j?usp=sharing)), sections 4–7. At prediction time `app/ml/batik_demand_model.py` applies the same scaling, calendar features and windowing (see [How It Works](#how-it-works)).

1. **Quality checks:** no missing values, no duplicate `(month, motif_name)` pairs, every quantity > 0, no missing months.
2. **Cleaning:** motif names trimmed and title-cased, then pivoted to a month × motif table.
3. **Calendar features**, known before the month starts so they are safe for forecasting: `month_sin`, `month_cos`, `ramadan_days`, `is_eid_month`, `months_to_eid`, `is_batik_day_month` (Hari Batik, 2 October).
4. **Chronological split:** last 6 months = test, the 6 months before = validation, the rest = training. No shuffling.
5. **Scaling:** min–max per motif, fitted on the training months only, so the validation and test months do not leak into the scaler.
6. **Windowing:** 6 months of history → next month. Each step holds the scaled quantity of month *t*, the calendar features of month *t+1* and a one-hot motif column, giving an input of shape `(6, 11)`. One model is trained for all 4 motifs.

## Model Comparison

Same data, same split, same metrics. Forecasts are made recursively for 1–3 months ahead (walk-forward), as the service does. LSTM and GRU are averaged over 5 training seeds because results on a small dataset vary by seed. MAE and RMSE are in pieces (potong).

| Model | Validation MAE | Test MAE | Test MAE std (5 seeds) | Test RMSE |
| --- | --- | --- | --- | --- |
| Baseline: mean of the last 3 months | 55.87 | 19.59 | 0.00 | 32.96 |
| **LSTM (16 units) + Dense(1)** | **24.92** | **14.01** | 2.99 | **18.94** |
| GRU (16 units) + Dense(1) | 28.97 | 17.91 | 2.59 | 26.45 |

- **Chosen model: LSTM.** It has the lowest validation MAE, and on the test months it beats the baseline (MAE 14.01 vs. 19.59, about 28% lower) and GRU (17.91).
- **Training:** Adam (learning rate 0.01), MSE loss, batch size 16, up to 300 epochs with early stopping (patience 30, best weights restored). The final models are retrained on all 60 months with the best epoch count of each seed; the service averages the 5 seed models.
- **Range:** `lower_bound` and `upper_bound` use the 80th percentile of the absolute error per motif and horizon on the validation and test months. It is a rough range, not a formal statistical interval.

## Model Download

The trained models are committed in `app/ml/artifacts/` and are also available as one archive on Google Drive: [a26-cs176-lstm-demand-model-v1.zip](https://drive.google.com/file/d/1TRRWCXo8gnHVKj4ggFqmGeEPpAuKLOPU/view?usp=sharing) (5 `.keras` models, one per seed, plus `model_metadata.json`).

To use them outside the service, unzip the archive and load each seed model:

```python
from tensorflow import keras
models = [keras.models.load_model(f"demand_model_seed{i}.keras") for i in range(1, 6)]
```

The service loads them from `app/ml/artifacts/` at startup, scales the last 6 months with the scaler stored in `model_metadata.json`, and averages the 5 predictions.

## Limitations

- Most of the training data is dummy (see [Data](#data)); accuracy on the shop's real orders can only be measured once enough real months are recorded.
- Only the 4 trained motifs can be forecast. The back-end marks other motifs (for example `Kotak`, `Garis`) as unavailable and, for the total, adds the mean of their last 3 months as a simple estimate.
- Ramadan and Idul Fitri dates are calendar estimates and should be checked against the government decree.

## Generative AI Feature

The dashboard summary ("Buat ringkasan") is a separate FastAPI service owned by the AI team: `POST /summary` at `https://a26-cs176-ai.vercel.app`, code in [`padiil/a26-cs176-deden-batik/ai-service`](https://github.com/padiil/a26-cs176-deden-batik/tree/main/ai-service). It sends the dashboard numbers and the forecasts from this service to Google Gemini (`gemini-3.1-flash-lite`) with a structured prompt and one few-shot example, checks that every number in the answer exists in the data, retries Gemini up to 3 times within 15 seconds, and falls back to a template summary built from the same numbers. Front-end never calls Gemini or this service directly; the back-end does.

## Sources

| Item | Used for | Source / licence |
| --- | --- | --- |
| Order notes of Galeri Batik Tasik Deden (June 2026) | Real rows of the dataset and the pattern of the dummy rows | Primary data from the shop, used with permission; not published |
| Dummy rows of `batik_demand_240.csv` | Training and evaluation | Made by the team |
| Calendar (Ramadan, Idul Fitri, Hari Batik) | Calendar features | National calendar, team estimate |
| TensorFlow / Keras, NumPy, pandas, matplotlib | Model, training, notebook | Open source (Apache 2.0, BSD, PSF-based) |
| FastAPI, pydantic-settings, Uvicorn | Serving | Open source (MIT, BSD) |
| Modal | Hosting the API | Modal free credits |
| Google Gemini API (`gemini-3.1-flash-lite`) | Summary wording (separate service) | Google AI Studio, free tier |

## Development

```bash
uv run ruff check .
uv run pytest -q
```

Run a single test file:

```bash
uv run pytest tests/test_batik_demand.py -q
```

## Deploy to Modal

One-time authentication:

```bash
uvx modal setup
```

Deploy:

```bash
uvx modal deploy modal_app.py
```

`modal_app.py` builds the container image from `pyproject.toml` and `uv.lock` via `uv_sync()`, mounts `app/`, and serves the FastAPI app with `@modal.asgi_app()` (`memory=2048`, `max_inputs=20`, scale-to-zero with `scaledown_window=300`).

After deploying, use the Web Function URL printed by the CLI (it ends with `.modal.run`), not the dashboard link. The first request after the container has scaled down triggers a cold start because TensorFlow and the 5 models are loaded at startup; call `GET /health` once to warm the container before a demo.

For a deployed frontend, set `APP_CORS_ORIGINS` as a JSON list in the `env` parameter of `@app.function` in `modal_app.py`, for example:

```python
env={
    "APP_ENVIRONMENT": "production",
    "APP_CORS_ORIGINS": '["https://your-frontend.vercel.app"]',
}
```
