from fastapi import APIRouter, Depends

from app.api.deps import get_batik_demand_service
from app.schemas.batik_demand_requests import BatikDemandPredictionRequest
from app.schemas.batik_demand_responses import BatikDemandPredictionResponse
from app.services.batik_demand_service import BatikDemandService

router = APIRouter(tags=["Batik Demand"])


# predict the next three months of order quantity for a specific batik motif using the LSTM ensemble
@router.post("/predict", response_model=BatikDemandPredictionResponse)
def predict_demand(
    request: BatikDemandPredictionRequest,
    service: BatikDemandService = Depends(get_batik_demand_service),
) -> BatikDemandPredictionResponse:
    return service.predict(request)
