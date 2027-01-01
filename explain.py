import re

scam_words = {
    "family member": {"mum", "mom", "dad", "son", "daughter", "grandma", "grandpa"},
    "delivery": {"delivery", "redelivery", "package", "parcel", "courier", "usps", "fedex", "dhl"},
    "job": {"job", "hiring", "recruiter", "salary", "employment", "vacancy"},
    "prize": {"prize", "winner", "won", "win", "lottery", "jackpot", "congratulations"},
    "bank": {"bank", "banking", "account", "debit", "credit", "transaction", "interac"},
}


def scam_category(text):
    words = set(re.findall(r"\w+", text.lower()))
    counts = {kind: len(words & clues) for kind, clues in scam_words.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] else None


def explain(text, reasons):
    category = scam_category(text)
    if category:
        print(f"Likely scam: {category}")
    print("Because of: " + ", ".join(reasons))
