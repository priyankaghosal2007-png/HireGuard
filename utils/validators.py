"""Input validation and sanitization for job advertisement submissions."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

ALLOWED_EMPLOYMENT_TYPES = {
    "Full-time",
    "Part-time",
    "Internship",
    "Contract",
    "Temporary",
    "Freelance",
    "Not specified",
}

_DOMAIN_PATTERN = re.compile(
    r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,63}$"
)


def _clean_field(value: Any, max_len: int) -> str:
    if value is None:
        return ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(value))
    return text.strip()[:max_len]


def normalize_website(url: str) -> tuple[str, str | None]:
    """Validate and normalize an optional company website URL."""
    cleaned = url.strip()
    if not cleaned:
        return "", None

    lowered = cleaned.lower()
    if lowered.startswith(("javascript:", "data:", "vbscript:", "file:")):
        return "", "Company website uses an unsupported URL scheme."

    candidate = cleaned if "://" in cleaned else f"https://{cleaned}"
    parsed = urlparse(candidate)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "", "Please enter a valid company website URL (e.g., https://company.com)."

    hostname = parsed.hostname or ""
    if hostname != "localhost" and not _DOMAIN_PATTERN.match(hostname):
        # Allow valid IPv4 only if explicitly typed, otherwise require valid domain
        if not re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", hostname):
            return "", "Please enter a valid domain name for the company website."

    return candidate, None


def validate_job_submission(payload: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Validate job posting fields and return (sanitized_data, field_errors)."""
    errors: dict[str, str] = {}

    title = _clean_field(payload.get("title"), 150)
    company_name = _clean_field(payload.get("company_name"), 150)
    location = _clean_field(payload.get("location"), 150)
    salary = _clean_field(payload.get("salary"), 100)
    raw_website = _clean_field(payload.get("company_website"), 250)
    employment_type = _clean_field(payload.get("employment_type"), 40) or "Not specified"
    description = _clean_field(payload.get("description"), 15000)

    if len(title) < 3:
        errors["title"] = "Job title is required and must be at least 3 characters."

    if len(company_name) < 2:
        errors["company_name"] = "Company name is required and must be at least 2 characters."

    if len(location) < 2:
        errors["location"] = "Job location is required (e.g., Bengaluru, Remote, New York)."

    if employment_type not in ALLOWED_EMPLOYMENT_TYPES:
        employment_type = "Not specified"

    company_website, website_err = normalize_website(raw_website)
    if website_err:
        errors["company_website"] = website_err

    if len(description) < 30:
        errors["description"] = (
            "Job description is required and must be at least 30 characters for accurate analysis."
        )

    sanitized = {
        "title": title,
        "company_name": company_name,
        "location": location,
        "salary": salary,
        "company_website": company_website,
        "employment_type": employment_type,
        "description": description,
    }
    return sanitized, errors
