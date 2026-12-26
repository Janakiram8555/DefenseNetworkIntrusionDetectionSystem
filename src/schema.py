from pydantic import BaseModel,ConfigDict, Field

class networkFlowInput(BaseModel):
    model_config=ConfigDict(extra="forbid")
    dur:float=Field(..., ge=0.0)
    spkts:int=Field(..., ge=0.0)
    dpkts: int = Field(..., ge=0)
    sbytes: int = Field(..., ge=0)
    dbytes: int = Field(..., ge=0)
    rate: float = Field(..., ge=0.0)
    sttl: int = Field(..., ge=0, le=255)
    dttl: int = Field(..., ge=0, le=255)
    sload: float = Field(..., ge=0.0)
    dload: float = Field(..., ge=0.0)
    sinpkt: float = Field(..., ge=0.0)
    dinpkt: float = Field(..., ge=0.0)
    proto: str = Field(..., min_length=1)
    service: str = Field(..., min_length=1)
    state: str = Field(..., min_length=1)
class IntrusionPredictionItem(BaseModel):
    attack_probability: float
    is_intrusion: bool
    threshold_used: float

class IntrusionBatchResponse(BaseModel):
    model_name: str
    alias: str
    count: int
    results: list[IntrusionPredictionItem]    