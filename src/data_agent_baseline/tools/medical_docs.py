from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class MedicalDocRecord:
    patient_id: str
    birth_year: int | None
    creatinine: float | None
    creatinine_evidence: str
    patient_evidence: str


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def _patient_chunks(text: str) -> list[tuple[str, str]]:
    matches = list(
        re.finditer(
            r"(?:Medical Record Number|file number|patient(?: profile| registered| associated with| with| )?)\s+(\d{4,8})",
            text,
            flags=re.IGNORECASE,
        )
    )
    chunks: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        patient_id = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else min(match.start() + 1200, len(text))
        chunks.append((patient_id, text[match.start() : end]))
    return chunks


def _extract_birth_year(chunk: str) -> int | None:
    for sentence in _sentences(chunk):
        if re.search(r"born|birthday|birthdate|date of birth", sentence, flags=re.IGNORECASE):
            years = [int(year) for year in re.findall(r"\b(19\d{2}|20\d{2})\b", sentence)]
            if years:
                return years[-1]
    return None


def _extract_creatinine(chunk: str) -> float | None:
    values: list[float] = []
    for sentence in _sentences(chunk):
        if re.search(r"creatinine|\bCRE\b", sentence, flags=re.IGNORECASE):
            numbers = [
                float(value)
                for value in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*mg/dL", sentence)
            ]
            if numbers:
                values.append(numbers[-1])
    if not values:
        return None
    return values[-1]


def extract_medical_doc_records(
    *,
    context_root: Path,
    patient_path: str = "doc/Patient.md",
    laboratory_path: str = "doc/Laboratory.md",
) -> list[MedicalDocRecord]:
    patient_text = (context_root / patient_path).read_text(errors="replace")
    laboratory_text = (context_root / laboratory_path).read_text(errors="replace")

    birth_years: dict[str, tuple[int | None, str]] = {}
    for patient_id, chunk in _patient_chunks(patient_text):
        birth_year = _extract_birth_year(chunk)
        existing = birth_years.get(patient_id)
        if existing is None or (existing[0] is None and birth_year is not None):
            birth_years[patient_id] = (birth_year, chunk[:700])

    renal_start = laboratory_text.lower().find("assessment of renal function")
    renal_text = laboratory_text[renal_start:] if renal_start >= 0 else laboratory_text
    records: list[MedicalDocRecord] = []
    for patient_id, chunk in _patient_chunks(renal_text):
        creatinine = _extract_creatinine(chunk)
        if creatinine is None:
            continue
        birth_year, patient_evidence = birth_years.get(patient_id, (None, ""))
        records.append(
            MedicalDocRecord(
                patient_id=patient_id,
                birth_year=birth_year,
                creatinine=creatinine,
                creatinine_evidence=chunk[:700],
                patient_evidence=patient_evidence,
            )
        )
    return records


def count_abnormal_creatinine_under_age(
    *,
    context_root: Path,
    age_limit: int = 70,
    current_year: int | None = None,
    abnormal_threshold: float = 1.2,
) -> dict[str, Any]:
    effective_year = current_year or datetime.now(timezone.utc).year
    records = extract_medical_doc_records(context_root=context_root)
    matched = [
        record
        for record in records
        if record.creatinine is not None
        and record.creatinine > abnormal_threshold
        and record.birth_year is not None
        and effective_year - record.birth_year < age_limit
    ]
    distinct_matched: dict[str, MedicalDocRecord] = {}
    for record in matched:
        distinct_matched.setdefault(record.patient_id, record)
    return {
        "count": len(distinct_matched),
        "current_year": effective_year,
        "age_limit": age_limit,
        "abnormal_threshold": abnormal_threshold,
        "matched_patient_ids": sorted(distinct_matched),
        "matched_records": [
            {
                "patient_id": record.patient_id,
                "birth_year": record.birth_year,
                "age": effective_year - record.birth_year if record.birth_year else None,
                "creatinine": record.creatinine,
                "creatinine_evidence": record.creatinine_evidence,
                "patient_evidence": record.patient_evidence,
            }
            for record in distinct_matched.values()
        ],
        "record_count": len(records),
    }
