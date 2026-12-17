from fastapi import HTTPException

from app.ml.batik_demand_model import BatikDemandModel
from app.schemas.batik_demand_requests import BatikDemandPredictionRequest
from app.schemas.batik_demand_responses import BatikDemandPredictionResponse
from app.services.prediction_formatters import to_batik_demand_prediction_response


class BatikDemandService:
  # initializes the BatikDemandService with a BatikDemandModel instance, which is used to forecast future batik motif demand using an LSTM ensemble
  def __init__(self, model: BatikDemandModel) -> None:
    self._model = model

  # predict the next three months of demand for a single motif given a BatikDemandPredictionRequest, returning a BatikDemandPredictionResponse
  def predict(self, request: BatikDemandPredictionRequest) -> BatikDemandPredictionResponse:
    try:
      raw_result = self._model.predict(request.motif_name, request.last_quantities, request.last_month)
    except ValueError as exc:
      raise HTTPException(status_code=422, detail=str(exc))
    return to_batik_demand_prediction_response(request, raw_result)
