from typing import Annotated

from pydantic import BaseModel, Field

# This file defines the request schemas for batik demand prediction endpoints. The client sends the last six monthly order quantities for one motif, and the service forecasts the next three months.

REQUIRED_HISTORY_MONTHS = 6
MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


class BatikDemandPredictionInput(BaseModel):
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "motif_name": "Melati",
                    "last_quantities": [100, 102, 101, 99, 103, 100],
                    "last_month": "2026-11",
                }
            ]
        }
    }

    motif_name: str = Field(..., examples=["Melati"], description="Batik motif name")
    last_quantities: list[Annotated[float, Field(ge=0)]] = Field(
        ...,
        min_length=REQUIRED_HISTORY_MONTHS,
        max_length=REQUIRED_HISTORY_MONTHS,
        description="Last 6 consecutive monthly order quantities, chronologically ordered",
    )
    last_month: str = Field(
        ...,
        pattern=MONTH_PATTERN,
        examples=["2026-11"],
        description="Month (YYYY-MM) of the last entry in last_quantities",
    )


# Backward-compatible alias used across services and routers.
BatikDemandPredictionItem = BatikDemandPredictionInput


class BatikDemandPredictionRequest(BatikDemandPredictionInput):
    pass
