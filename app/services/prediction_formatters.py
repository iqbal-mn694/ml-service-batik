from app.schemas.batik_demand_requests import BatikDemandPredictionInput
from app.schemas.batik_demand_responses import (
    BatikDemandPredictionResponse,
    MonthlyDemandPrediction,
)


# maps the raw forecast records from the model into the batik demand response schema
def to_batik_demand_prediction_response(
    item: BatikDemandPredictionInput,
    raw_result: dict,
) -> BatikDemandPredictionResponse:
    return BatikDemandPredictionResponse(
        motif_name=item.motif_name,
        last_month=item.last_month,
        predictions=[
            MonthlyDemandPrediction(
                month=record["month"],
                forecast=record["forecast"],
                lower_bound=record["lower_bound"],
                upper_bound=record["upper_bound"],
            )
            for record in raw_result["predictions"]
        ],
    )
