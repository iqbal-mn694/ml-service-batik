from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.ml.batik_demand_model import BatikDemandModel, _add_months, _parse_month

client = TestClient(app)

MOTIFS = ["Melati", "Ondel", "Sasiko", "Truntum"]

DEMAND_PAYLOAD = {
    "motif_name": "Melati",
    "last_quantities": [100, 102, 101, 99, 103, 100],
    "last_month": "2026-11",
}


def fresh_model() -> BatikDemandModel:
    return BatikDemandModel(get_settings().ml_artifacts_dir)


def test_model_loads_five_seed_models():
    model = fresh_model()

    assert len(model._models) == 5
    assert model._motifs == MOTIFS


def test_build_window_has_eleven_features():
    model = fresh_model()
    year, month = _parse_month("2026-11")
    months = [_add_months(year, month, offset) for offset in range(-5, 1)]

    window = model._build_window(DEMAND_PAYLOAD["last_quantities"], months, "Melati")

    assert window.shape == (6, 11)


def test_predict_endpoint_returns_three_months():
    response = client.post("/api/v1/predict", json=DEMAND_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["motif_name"] == "Melati"
    assert [prediction["month"] for prediction in body["predictions"]] == [
        "2026-12",
        "2027-01",
        "2027-02",
    ]
    for prediction in body["predictions"]:
        assert prediction["lower_bound"] <= prediction["forecast"] <= prediction["upper_bound"]


def test_predict_endpoint_rejects_unknown_motif_with_422():
    payload = {**DEMAND_PAYLOAD, "motif_name": "Batik Tidak Ada"}

    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 422
    assert "motif" in response.json()["detail"].lower()


def test_predict_endpoint_rejects_wrong_history_length_with_422():
    payload = {**DEMAND_PAYLOAD, "last_quantities": [100, 102, 101, 99, 103]}

    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 422


def test_predict_endpoint_rejects_unsupported_calendar_with_422():
    payload = {**DEMAND_PAYLOAD, "last_month": "2027-02"}

    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 422
    assert "calendar" in response.json()["detail"].lower()
