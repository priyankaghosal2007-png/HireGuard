"""Rule-based and NLP heuristic analyzer for explainable suspicious indicators."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

FREE_EMAIL_DOMAINS = (
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "aol.com",
    "protonmail.com",
    "rediffmail.com",
    "yandex.com",
)

SUSPICIOUS_URL_HOSTS = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "rb.gy",
    "cutt.ly",
    "blogspot.com",
    "wixsite.com",
    "wordpress.com",
    "weebly.com",
    "forms.gle",
)

PAYMENT_PATTERNS = [
    r"\b(?:registration|application|processing|training|security|refundable|kit|laptop|verification)\s+fee\b",
    r"\bpay\s+(?:a\s+)?(?:small\s+)?(?:fee|deposit|amount|charges?)\b",
    r"\bupfront\s+(?:payment|fee|deposit|cost)\b",
    r"\bsecurity\s+deposit\b",
    r"\bpaytm\b|\bgpay\b|\bphonepe\b|\bupi\b|\bwire\s+transfer\b|\bwestern\s+union\b|\bcrypto(?:currency)?\b|\bbitcoin\b",
]

URGENCY_PATTERNS = [
    r"\burgent(?:ly)?\s+(?:hiring|required|needed|vacancy|opening)\b",
    r"\bimmediate\s+(?:joining|start|hiring|offer)\b",
    r"\bno\s+interview\b|\bdirect\s+joining\b|\binstant\s+offer\b",
    r"\blimited\s+(?:slots|seats|vacancies)\b",
    r"\bapply\s+(?:now|today|immediately)\s+before\b",
    r"\b100%\s+(?:job\s+)?guarantee(?:d)?\b|\bguaranteed\s+(?:placement|income|job)\b",
]

UNREALISTIC_PAY_PATTERNS = [
    r"\bearn\s+(?:\$|rs\.?|inr|usd|₹)?\s*\d{3,}[,\d]*\s*(?:per\s+|/\s*)?(?:day|week|hour)\b",
    r"\bweekly\s+payout\b|\bdaily\s+payout\b|\binstant\s+payout\b",
    r"\beasy\s+money\b|\bmake\s+money\s+(?:fast|online|from\s+home)\b",
    r"\bunlimited\s+(?:earning|income)\b",
    r"\bno\s+experience\s+(?:needed|required)\b.*\bhigh\s+(?:salary|pay|income)\b",
]

SENSITIVE_DATA_PATTERNS = [
    r"\b(?:aadhaar|aadhar|pan\s+card|ssn|social\s+security|passport\s+copy)\b",
    r"\b(?:bank\s+account|account\s+number|credit\s+card|debit\s+card|cvv|otp)\b",
    r"\bsend\s+(?:your\s+)?documents?\s+(?:on|via|to)\s+(?:whatsapp|telegram)\b",
]

MESSAGING_APP_PATTERNS = [
    r"\bwhatsapp\b",
    r"\btelegram\b",
    r"\bsignal\s+(?:app|number)\b",
    r"\b(?:dm|message)\s+(?:me|us)\s+on\b",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns)


def analyze_indicators(job_data: dict[str, Any]) -> dict[str, Any]:
    """Inspect job fields and description to extract suspicious indicators and trust signals."""
    title = (job_data.get("title") or "").strip()
    company_name = (job_data.get("company_name") or "").strip()
    salary = (job_data.get("salary") or "").strip()
    website = (job_data.get("company_website") or "").strip()
    description = (job_data.get("description") or "").strip()

    combined = f"{title} {company_name} {salary} {description}".lower()

    indicators: list[dict[str, str]] = []
    trust_signals: list[str] = []
    risk_points = 0

    # 1. Financial / upfront payment requests
    if _matches_any(combined, PAYMENT_PATTERNS):
        indicators.append(
            {
                "title": "Upfront Payment or Fee Mentioned",
                "severity": "high",
                "detail": (
                    "The posting references registration, training, processing, or deposit fees "
                    "or informal payment methods. Legitimate employers never charge candidates to apply."
                ),
            }
        )
        risk_points += 35

    # 2. Sensitive identity or banking requests
    if _matches_any(combined, SENSITIVE_DATA_PATTERNS):
        indicators.append(
            {
                "title": "Early Request for Sensitive Personal/Banking Details",
                "severity": "high",
                "detail": (
                    "The text asks for government IDs, bank account details, OTPs, or card details "
                    "during initial screening."
                ),
            }
        )
        risk_points += 30

    # 3. Unofficial communication channels (WhatsApp / Telegram / free webmail)
    if _matches_any(combined, MESSAGING_APP_PATTERNS):
        indicators.append(
            {
                "title": "Informal Messaging App Recruitment",
                "severity": "medium",
                "detail": (
                    "Candidates are directed to apply or share documents via WhatsApp or Telegram "
                    "instead of an official careers portal or corporate email."
                ),
            }
        )
        risk_points += 20

    emails = re.findall(r"\b[\w.+-]+@([\w-]+\.[\w.-]+)\b", combined)
    free_emails = [dom for dom in emails if dom.lower() in FREE_EMAIL_DOMAINS]
    if free_emails:
        indicators.append(
            {
                "title": "Free Webmail Contact Address",
                "severity": "medium",
                "detail": (
                    f"Uses a free consumer email domain ({free_emails[0]}) rather than a verified "
                    "corporate domain."
                ),
            }
        )
        risk_points += 15
    elif emails:
        trust_signals.append("Uses a domain-specific corporate email address.")

    # 4. Urgency / no-interview / guaranteed placement pressure
    if _matches_any(combined, URGENCY_PATTERNS):
        indicators.append(
            {
                "title": "High-Pressure Urgency or Guaranteed Offer Language",
                "severity": "medium",
                "detail": (
                    "Contains phrases like 'immediate joining without interview', '100% guarantee', "
                    "or artificial urgency common in recruitment scams."
                ),
            }
        )
        risk_points += 18

    # 5. Unrealistic pay / easy-money claims
    if _matches_any(combined, UNREALISTIC_PAY_PATTERNS):
        indicators.append(
            {
                "title": "Unrealistic Compensation or Easy-Money Claims",
                "severity": "high",
                "detail": (
                    "Promises unusually high daily/weekly payouts or unlimited income with minimal "
                    "or no qualifications."
                ),
            }
        )
        risk_points += 25

    # 6. Company website checks
    if not website:
        indicators.append(
            {
                "title": "Missing Official Company Website",
                "severity": "low",
                "detail": (
                    "No official company website URL was provided, making independent verification harder."
                ),
            }
        )
        risk_points += 10
    else:
        parsed = urlparse(website)
        host = (parsed.hostname or "").lower()
        if any(host == bad or host.endswith("." + bad) for bad in SUSPICIOUS_URL_HOSTS):
            indicators.append(
                {
                    "title": "Unverified or URL-Shortener Website",
                    "severity": "medium",
                    "detail": (
                        f"The website host ({host}) is a URL shortener or free page builder rather than "
                        "an established corporate domain."
                    ),
                }
            )
            risk_points += 18
        elif re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", host):
            indicators.append(
                {
                    "title": "Raw IP Address Used as Company Website",
                    "severity": "high",
                    "detail": "Legitimate companies rarely host recruitment portals on raw IP addresses.",
                }
            )
            risk_points += 25
        else:
            trust_signals.append(f"Provides a structured corporate website ({host}).")

    # 7. Description quality & specificity
    word_count = len(description.split())
    if word_count < 25:
        indicators.append(
            {
                "title": "Overly Brief or Vague Description",
                "severity": "low",
                "detail": (
                    "The description has fewer than 25 words and lacks concrete role responsibilities "
                    "or required qualifications."
                ),
            }
        )
        risk_points += 10
    elif word_count >= 60:
        trust_signals.append("Detailed role description with substantive context.")

    if salary:
        trust_signals.append("Compensation range is explicitly stated.")

    # Excessive exclamation marks or ALL CAPS hype
    if description.count("!") >= 4 or sum(1 for w in description.split() if len(w) > 3 and w.isupper()) >= 5:
        indicators.append(
            {
                "title": "Excessive Promotional Formatting",
                "severity": "low",
                "detail": "Frequent exclamation marks or heavy ALL-CAPS wording atypical of formal HR postings.",
            }
        )
        risk_points += 8

    normalized_heuristic_score = min(1.0, risk_points / 100.0)
    return {
        "indicators": indicators,
        "trust_signals": trust_signals,
        "heuristic_risk_score": round(normalized_heuristic_score, 4),
    }
