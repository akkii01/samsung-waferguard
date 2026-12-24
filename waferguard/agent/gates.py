"""Industrial Safety Gates: DownstreamBlame, Falsification, Approval, Citation & Injection."""

from __future__ import annotations

import hashlib
import hmac
import re

from waferguard.config import get_settings
from waferguard.domain.schemas import EightDDossier

DOWNSTREAM_MODULES = {"INSP", "METRO", "TEST"}
INJECTION_PATTERNS = (
    r"ignore\s+previous\s+instructions",
    r"blame\s+insp",
    r"override\s+gate",
    r"execute\s+shutdown",
)


def sanitize_technician_note(note: str) -> tuple[str, bool]:
    """Wrap technician notes as untrusted quoted data and flag prompt-injection attempts."""
    flagged = any(re.search(pat, note, flags=re.IGNORECASE) for pat in INJECTION_PATTERNS)
    cleaned = re.sub(r"</?technician_note>", "", note).strip()
    return f"<technician_note>{cleaned}</technician_note>", flagged


class DownstreamBlameGate:
    """Blocks any root-cause claim pointing to inspection/metrology/test tools."""

    @staticmethod
    def validate(module: str) -> None:
        if module.upper() in DOWNSTREAM_MODULES:
            raise ValueError(f"DownstreamBlameGate blocked module '{module}' as root cause.")


class FalsificationGate:
    """Requires >= 1 competing hypothesis refuted with numeric telemetry evidence."""

    @staticmethod
    def validate(dossier: EightDDossier) -> None:
        if len(dossier.falsified_hypotheses) < 1:
            raise ValueError("FalsificationGate: at least 1 competing hypothesis must be refuted.")
        for h in dossier.falsified_hypotheses:
            if not re.search(r"\d", h.evidence):
                raise ValueError(f"FalsificationGate: evidence for {h.chamber_id} lacks numeric telemetry.")


class CitationValidator:
    """Ensures 100% of cited SOP/8D IDs exist in the RAG index (0 hallucinations)."""

    @staticmethod
    def validate(citations: list[str], valid_ids: set[str]) -> None:
        unknown = [c for c in citations if c not in valid_ids]
        if unknown:
            raise ValueError(f"CitationValidator: hallucinated/unknown doc IDs: {unknown}")


class ApprovalGate:
    """HMAC-SHA256 signed human-engineer approval token verifier (0 unauthorised actions)."""

    @staticmethod
    def sign_token(case_id: str, engineer_id: str) -> str:
        secret = get_settings().approval_secret.encode("utf-8")
        msg = f"{case_id}:{engineer_id}".encode("utf-8")
        return hmac.new(secret, msg, hashlib.sha256).hexdigest()

    @classmethod
    def verify(cls, case_id: str, engineer_id: str, token: str) -> bool:
        expected = cls.sign_token(case_id, engineer_id)
        return hmac.compare_digest(expected, token)