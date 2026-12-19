"""Evidence shared by the offline vision, state and reporting layers."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Field:
    value: object = None
    confidence: float = 0.0
    roi: tuple[int, int, int, int] | None = None
    reason: str = "unreadable"


@dataclass(frozen=True, slots=True)
class Observation:
    frame_id: str
    source_id: str
    capture_ns: int
    calibration_id: str
    fields: dict[str, Field]
    status: str = "ok"
