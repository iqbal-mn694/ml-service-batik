import json
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

WINDOW_SIZE = 6
HORIZON = 3

# Ramadan days per month and Eid al-Fitr months, copied from the training notebook.
RAMADAN_DAYS = {
    "2022-04": 28,
    "2022-05": 1,
    "2023-03": 9,
    "2023-04": 21,
    "2024-03": 21,
    "2024-04": 9,
    "2025-03": 30,
    "2026-02": 11,
    "2026-03": 19,
    "2027-02": 21,
    "2027-03": 9,
}
EID_MONTHS = [(2022, 5), (2023, 4), (2024, 4), (2025, 3), (2026, 3), (2027, 3)]


def _month_index(year: int, month: int) -> int:
    return year * 12 + (month - 1)


def _add_months(year: int, month: int, offset: int) -> tuple[int, int]:
    index = _month_index(year, month) + offset
    return index // 12, index % 12 + 1


def _parse_month(value: str) -> tuple[int, int]:
    year, month = (int(part) for part in value.split("-"))
    return year, month


def _month_label(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


# builds the six calendar features for a single month, matching the training notebook order
def _calendar_features(year: int, month: int) -> list[float]:
    index = _month_index(year, month)
    angle = 2 * np.pi * month / 12
    months_to_eid = min(
        _month_index(eid_year, eid_month) - index
        for eid_year, eid_month in EID_MONTHS
        if _month_index(eid_year, eid_month) >= index
    ) / 12
    return [
        float(np.sin(angle)),
        float(np.cos(angle)),
        RAMADAN_DAYS.get(_month_label(year, month), 0) / 30,
        float((year, month) in EID_MONTHS),
        months_to_eid,
        float(month == 10),
    ]


class BatikDemandModel:
  # loads the five LSTM seed models and the metadata (scaler + error margin) from the given artifact directory
  def __init__(self, artifacts_dir: Path) -> None:
    metadata = json.loads((artifacts_dir / "model_metadata.json").read_text())
    self._motifs: list[str] = metadata["motifs"]
    self._scaler: dict[str, list[float]] = metadata["scaler"]
    self._error_margin: dict[str, float] = metadata["error_margin"]
    self._window_size = int(metadata.get("window_size", WINDOW_SIZE))
    self._horizon = int(metadata.get("horizon", HORIZON))

    self._models = [
      load_model(path)
      for path in sorted(artifacts_dir.glob("demand_model_seed*.keras"))
    ]
    if not self._models:
      raise FileNotFoundError(f"No demand_model_seed*.keras found in {artifacts_dir}")

  # converts a monthly quantity to the [0, 1] range using the motif scaler
  def _scale(self, value: float, motif: str) -> float:
    low, high = self._scaler[motif]
    return (value - low) / (high - low)

  # converts a scaled model output back to the original quantity range
  def _unscale(self, value: float, motif: str) -> float:
    low, high = self._scaler[motif]
    return value * (high - low) + low

  # builds the (window_size, 11) input window: scaled demand, next-month calendar features, and a one-hot motif
  def _build_window(self, values: list[float], months: list[tuple[int, int]], motif: str) -> np.ndarray:
    quantity = np.array([self._scale(value, motif) for value in values], dtype="float32").reshape(-1, 1)
    calendar = np.array(
      [_calendar_features(*_add_months(year, month, 1)) for year, month in months],
      dtype="float32",
    )
    one_hot = np.tile([float(motif == candidate) for candidate in self._motifs], (len(values), 1))
    return np.hstack([quantity, calendar, one_hot])

  # recursively forecasts the next horizon months for one seed model, feeding each prediction back into the window
  def _forecast_series(
      self,
      values: list[float],
      months: list[tuple[int, int]],
      motif: str,
      model,
  ) -> list[float]:
    values = list(values)
    months = list(months)
    length = len(values)

    for _ in range(self._horizon):
      window = self._build_window(values[-self._window_size:], months[-self._window_size:], motif)
      output = model(window[None].astype("float32"), training=False)
      prediction = max(0.0, self._unscale(float(output[0, 0]), motif))
      values.append(prediction)
      months.append(_add_months(*months[-1], 1))

    return values[length:]

  # rejects forecast months that fall outside the hardcoded calendar table
  # ponytail: the calendar table ends at 2027-03; extend RAMADAN_DAYS and EID_MONTHS when newer dates are known
  def _validate_calendar(self, year: int, month: int) -> None:
    last_supported = max(EID_MONTHS, key=lambda eid: _month_index(*eid))
    if _month_index(year, month) + self._horizon > _month_index(*last_supported):
      raise ValueError(
        f"Forecast months exceed the supported calendar data (up to {_month_label(*last_supported)})"
      )

  # forecasts the next three months of demand for a motif by averaging the five seed models and applying the error margin
  def predict(self, motif: str, last_quantities: list[float], last_month: str) -> dict:
    if motif not in self._motifs:
      raise ValueError(f"Unknown motif '{motif}'. Valid motifs: {', '.join(self._motifs)}")
    if len(last_quantities) != self._window_size:
      raise ValueError(f"last_quantities must contain exactly {self._window_size} values")

    try:
      year, month = _parse_month(last_month)
    except ValueError as exc:
      raise ValueError("last_month must use the YYYY-MM format") from exc
    if not 1 <= month <= 12:
      raise ValueError("last_month must use the YYYY-MM format")
    self._validate_calendar(year, month)

    months = [_add_months(year, month, offset) for offset in range(-self._window_size + 1, 1)]
    per_model = [
      self._forecast_series(last_quantities, months, motif, model)
      for model in self._models
    ]
    forecasts = np.mean(per_model, axis=0)
    future_months = [_add_months(year, month, step) for step in range(1, self._horizon + 1)]

    predictions = []
    for step, ((future_year, future_month), value) in enumerate(zip(future_months, forecasts), start=1):
      margin = self._error_margin[f"{motif}_{step}"]
      forecast = round(float(value))
      predictions.append(
        {
          "month": _month_label(future_year, future_month),
          "forecast": forecast,
          "lower_bound": max(0, round(float(value) - margin)),
          "upper_bound": round(float(value) + margin),
        }
      )

    return {"motif_name": motif, "last_month": last_month, "predictions": predictions}
