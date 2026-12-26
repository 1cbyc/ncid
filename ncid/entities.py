import re

NIGERIAN_LOCATIONS = (
    "Lekki Phase 1", "Victoria Island", "Lagos Island", "Port Harcourt",
    "Wuse 2", "Lekki", "Ajah", "Ikeja", "Yaba", "Surulere", "Ikoyi", "Festac",
    "Wuse", "Garki", "Maitama", "Gwarinpa", "Abuja", "Lagos", "Ibadan", "Kano",
    "Enugu", "Onitsha", "Benin", "Aba", "Uyo", "Calabar", "Kaduna", "Warri",
    "Owerri", "Abeokuta", "Asaba", "Jos", "Ilorin", "Akure", "Ogun", "Rivers",
    "Anambra", "VI", "PH",
)

PAYMENT_CHANNELS = (
    "pay on delivery", "payment on delivery", "bank account", "account number",
    "ATM card", "OPay", "PalmPay", "Kuda", "Moniepoint", "GTBank", "Access Bank",
    "Zenith", "UBA", "FirstBank", "POS", "transfer", "aza", "POD", "deposit",
    "store credit", "cash refund",
)

AMOUNT_RE = re.compile(
    r"(?:₦|ngn\s*|naira\s*)(\d[\d,]*(?:\.\d+)?)\s*(k|m)?\b"
    r"|\b(\d+(?:\.\d+)?)\s*(k)\b"
    r"|\b(\d[\d,]*)\s*(?:naira)\b",
    re.IGNORECASE,
)
QUANTITY_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twenty|half)\s+"
    r"(pieces?|pcs|cartons?|packs?|bags?|bottles?|boxes?|dozens?|yards?|kegs?|jars?|pairs?|sets?|bundles?)\b",
    re.IGNORECASE,
)
ORDER_REF_RE = re.compile(r"\b(?:order\s*#?\s*|#)(\d{3,10})\b", re.IGNORECASE)
VARIANT_RE = re.compile(
    r"\b(?:size\s+\d{1,2}|xx?l|xl|medium|small|large|\d+(?:gb|tb|kg|l|ml|mah|w|watts?)|\d+-inch)\b",
    re.IGNORECASE,
)

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twenty": 20, "half": 0.5,
}


def extract_entities(text: str) -> dict:
    amounts = []
    for match in AMOUNT_RE.finditer(text):
        raw = match.group(0).strip()
        if match.group(1):
            num = float(match.group(1).replace(",", ""))
            mult = 1000 if (match.group(2) or "").lower() == "k" else 1_000_000 if (match.group(2) or "").lower() == "m" else 1
            val = num * mult
        elif match.group(3):
            val = float(match.group(3)) * 1000
        else:
            val = float(match.group(5).replace(",", ""))
        amounts.append({"text": raw, "amount_ngn": int(val) if val.is_integer() else val})

    quantities = []
    for match in QUANTITY_RE.finditer(text):
        num_str = match.group(1).lower()
        val = WORD_NUMBERS.get(num_str, int(num_str) if num_str.isdigit() else num_str)
        quantities.append({"text": match.group(0), "value": val, "unit": match.group(2).lower()})

    locations = []
    seen_loc = set()
    for loc in NIGERIAN_LOCATIONS:
        pattern = rf"\b{re.escape(loc)}\b"
        flags = 0 if loc in {"VI", "PH"} else re.IGNORECASE
        if re.search(pattern, text, flags=flags):
            key = loc.lower()
            if key not in seen_loc and not any(key in existing for existing in seen_loc):
                seen_loc.add(key)
                locations.append(loc)

    payments = []
    seen_pay = set()
    for ch in PAYMENT_CHANNELS:
        pattern = rf"\b{re.escape(ch)}\b"
        flags = 0 if ch in {"POS", "UBA", "POD"} else re.IGNORECASE
        if re.search(pattern, text, flags=flags):
            key = ch.lower()
            if key not in seen_pay:
                seen_pay.add(key)
                payments.append(ch)

    order_refs = [m.group(0) for m in ORDER_REF_RE.finditer(text)]
    variants = sorted({m.group(0) for m in VARIANT_RE.finditer(text)})

    return {
        "amounts": amounts,
        "quantities": quantities,
        "locations": locations,
        "payment_channels": payments,
        "order_refs": order_refs,
        "variants": variants,
    }
