"""Risk levels and suggested actions. Plain functions, no web framework."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LEVELS = ("low", "medium", "high")

ACTIONS = {
    "low": "No action needed; keep the standard process.",
    "medium": (
        "Monitor the order and warn the customer early if the seller has not handed it to the "
        "carrier by the hand-off deadline."
    ),
    "high": (
        "Contact the seller now to confirm shipment, consider a faster carrier, and warn the "
        "customer about a possible delay."
    ),
}


@dataclass(frozen=True)
class RiskBands:
    """Score cut-offs: below ``medium`` is low, from ``high`` upwards is high."""

    medium: float
    high: float
    derived: bool = False  # True when ``high`` was not logged at training time

    def __post_init__(self) -> None:
        if not 0.0 <= self.medium <= self.high <= 1.0:
            raise ValueError(f"invalid risk bands: medium={self.medium}, high={self.high}")


def risk_level(score: float, bands: RiskBands) -> str:
    if score >= bands.high:
        return "high"
    if score >= bands.medium:
        return "medium"
    return "low"


def parse_risk_bands(payload: dict[str, Any]) -> RiskBands:
    """Read bands from a training artifact; fall back to the plain threshold of older models."""
    bands = payload.get("risk_bands")
    if bands:
        return RiskBands(medium=float(bands["medium"]), high=float(bands["high"]))
    threshold = payload.get("threshold")
    if threshold is None:
        raise ValueError("the model artifact has neither risk bands nor a threshold")
    medium = float(threshold)
    return RiskBands(medium=medium, high=min(1.0, 2 * medium), derived=True)
