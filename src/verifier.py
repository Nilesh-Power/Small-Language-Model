"""Post-generation Citation & Coupled-Backup Verifier."""

from dataclasses import asdict, dataclass, field
import re
from typing import Any


CITATION_RE = re.compile(r"\[Citation:\s*([A-Za-z0-9_.\-]+)\s*\]")


@dataclass
class VerificationResult:
    """Audit result verifying schema validity, grounded citations, and blocked backup safety."""

    passed: bool
    total_claims: int
    grounded_claims: int
    unsupported_claim_count: int
    invalid_citations: list[str] = field(default_factory=list)
    blocked_backup_violations: list[str] = field(default_factory=list)
    sanitized_advisory: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_blocked_violation(text: str, blocked_backups: list[str]) -> str | None:
    low = text.lower()
    is_negated = any(
        neg in low
        for neg in [
            "do not",
            "don't",
            "never",
            "avoid",
            "block",
            "blocked",
            "unreliable",
            "unavailable",
            "cannot rely",
            "prohibit",
            "not rely",
        ]
    )

    if "WAAS_LPV_APPROACH" in blocked_backups:
        mentions_waas = ("waas" in low or "lpv" in low) and ("use" in low or "switch" in low or "fly" in low or "plan" in low or "approach" in low)
        if mentions_waas and not is_negated and "ils" not in low and "lnav" not in low:
            return f"Forbidden recommendation of blocked WAAS_LPV_APPROACH: {text}"

    if "POLAR_SATCOM_CPDLC" in blocked_backups:
        mentions_satcom_switch = ("switch to satcom" in low or "use satcom" in low or "rely on satcom" in low or "fallback to satcom" in low)
        if mentions_satcom_switch and not is_negated:
            return f"Forbidden recommendation of blocked POLAR_SATCOM_CPDLC: {text}"

    if "HF_RADIO_VOICE_DATA" in blocked_backups:
        mentions_hf_switch = ("switch to hf" in low or "rely on hf" in low or "use hf radio" in low)
        if mentions_hf_switch and not is_negated:
            return f"Forbidden recommendation of blocked HF_RADIO_VOICE_DATA: {text}"

    return None


def verify_advisory(
    advisory_json: dict[str, Any],
    retrieved_doc_ids: list[str],
    blocked_backups: list[str],
    enforce_sanitization: bool = True,
) -> VerificationResult:
    """Verify every claim has a valid retrieved citation and respects blocked_backups."""
    valid_ids = set(retrieved_doc_ids)
    required_keys = [
        "conflict_summary",
        "satellite_precautions",
        "aviation_precautions",
        "alternate_routing_and_fallbacks",
    ]
    sanitized: dict[str, Any] = {
        "conflict_summary": str(advisory_json.get("conflict_summary", "")).strip(),
        "satellite_precautions": [],
        "aviation_precautions": [],
        "alternate_routing_and_fallbacks": [],
    }
    for k in required_keys:
        if k not in advisory_json:
            return VerificationResult(
                passed=False,
                total_claims=0,
                grounded_claims=0,
                unsupported_claim_count=1,
                invalid_citations=[f"Missing key: {k}"],
                blocked_backup_violations=[],
                sanitized_advisory=sanitized,
            )

    total_claims = 0
    grounded = 0
    unsupported = 0
    invalid_cits: list[str] = []
    violations: list[str] = []

    for section in ["satellite_precautions", "aviation_precautions", "alternate_routing_and_fallbacks"]:
        items = advisory_json.get(section, [])
        if not isinstance(items, list):
            items = [str(items)]
        kept: list[str] = []
        for raw_item in items:
            item = str(raw_item).strip()
            if not item:
                continue
            total_claims += 1
            cits = CITATION_RE.findall(item)
            has_valid = any(c in valid_ids for c in cits)
            bad_cits = [c for c in cits if c not in valid_ids]
            if bad_cits:
                invalid_cits.extend(bad_cits)

            violation = _check_blocked_violation(item, blocked_backups)
            if violation:
                violations.append(violation)

            if has_valid and not bad_cits and not violation:
                grounded += 1
                kept.append(item)
            else:
                unsupported += 1
                if not enforce_sanitization:
                    kept.append(item)
        sanitized[section] = kept

    passed = (unsupported == 0 and len(invalid_cits) == 0 and len(violations) == 0 and total_claims > 0)
    return VerificationResult(
        passed=passed,
        total_claims=total_claims,
        grounded_claims=grounded,
        unsupported_claim_count=unsupported,
        invalid_citations=invalid_cits,
        blocked_backup_violations=violations,
        sanitized_advisory=sanitized,
    )
