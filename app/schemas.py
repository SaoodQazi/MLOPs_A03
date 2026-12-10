from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

FEATURE_COLUMNS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                   "Population", "AveOccup", "Latitude", "Longitude"]


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.023810,
        "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23}})
    MedInc: float = Field(gt=0, le=100)
    HouseAge: float = Field(ge=0, le=100)
    AveRooms: float = Field(gt=0, le=200)
    AveBedrms: float = Field(gt=0, le=100)
    Population: float = Field(gt=0, le=100_000)
    AveOccup: float = Field(gt=0, le=2_000)
    Latitude: float = Field(ge=32.0, le=42.5)
    Longitude: float = Field(ge=-125.0, le=-114.0)


class PredictResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchRequest(BaseModel):
    records: List[HouseFeatures] = Field(min_length=1, max_length=50)


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str


class ReloadResponse(BaseModel):
    status: str
    previous_version: Optional[str]
    new_version: str
