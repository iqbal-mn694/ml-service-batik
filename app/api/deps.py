from fastapi import Depends

from app.core.config import get_settings
from app.ml.batik_demand_model import BatikDemandModel
from app.services.batik_demand_service import BatikDemandService

# initialize the model to None; it will be loaded on first access
_batik_demand_model: BatikDemandModel | None = None


# get the batik demand model, loading it if it hasn't been loaded yet
def get_batik_demand_model() -> BatikDemandModel:
    global _batik_demand_model
    if _batik_demand_model is None:
        settings = get_settings()
        _batik_demand_model = BatikDemandModel(settings.ml_artifacts_dir)
    return _batik_demand_model


# load the models at startup to fail fast if any model is missing or broken
def preload_models() -> None:
    get_batik_demand_model()


# get the batik demand service, which depends on the batik demand model
def get_batik_demand_service(
    model: BatikDemandModel = Depends(get_batik_demand_model),
) -> BatikDemandService:
    return BatikDemandService(model)
