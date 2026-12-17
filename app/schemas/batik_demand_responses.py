from pydantic import BaseModel


# monthly demand prediction schema, one entry per forecast horizon month
class MonthlyDemandPrediction(BaseModel):
    month: str
    forecast: int
    lower_bound: int
    upper_bound: int


# response schema for batik demand predictions
class BatikDemandPredictionResponse(BaseModel):
    motif_name: str
    last_month: str
    predictions: list[MonthlyDemandPrediction]
