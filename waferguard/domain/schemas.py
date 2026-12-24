"""Domain Pydantic schemas & slots dataclasses (PRD Section 6.3)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


@dataclass(slots=True, frozen=True)
class RouteStep:
    step_seq: int
    step_name: str
    module: str
    chamber_id: str
    track_in_ts: datetime
    track_out_ts: datetime


@dataclass(slots=True, frozen=True)
class WaferLotDescriptor:
    lot_id: str
    product: str
    wafer_rows: tuple[int, ...]
    route: tuple[RouteStep, ...]
    test_ts: datetime


class ContainmentAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    action: str
    target: str
    rationale: str


class RootCause(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chamber_id: str
    module: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


class FalsifiedHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chamber_id: str
    module: str
    evidence: str = Field(min_length=10)


class EightDDossier(BaseModel):
    """Strict 8D Containment Dossier with Downstream-Blame validator (PRD Sec 6.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^EXC-\d{4}-\d{4}-\d{4}$")
    d2_problem: str = Field(min_length=40)
    d3_containment: list[ContainmentAction] = Field(min_length=1)
    d4_root_cause: RootCause
    falsified_hypotheses: list[FalsifiedHypothesis] = Field(min_length=1)
    d5_corrective: list[str] = Field(min_length=1)
    citations: list[str] = Field(min_length=1)
    status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"] = "PENDING_APPROVAL"

    @field_validator("d4_root_cause")
    @classmethod
    def not_downstream(cls, v: RootCause) -> RootCause:
        if v.module.upper() in {"INSP", "METRO", "TEST"}:
            raise ValueError("detection tool cannot be named as root cause")
        return v