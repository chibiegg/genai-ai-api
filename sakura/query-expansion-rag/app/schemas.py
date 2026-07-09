from pydantic import BaseModel


class EstimatedCostInfo(BaseModel):
    estimatedCost: float
    currency: str

    class Config:
        extra = "allow"  # Allow dynamic fields like inputTokens, etc.


class UsageSummaryEntry(BaseModel):
    modelVersion: str
    requestCount: int
    tokens: dict[str, int]
    estimatedCostInfo: EstimatedCostInfo | None = None


class ResponseBody(BaseModel):
    outputs: str
    usageMetadata: list[UsageSummaryEntry] | None = None


class ErrorResponse(BaseModel):
    error: str
