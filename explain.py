import re

scam_words = {
    "family member": {"mum", "mom", "dad", "son", "daughter", "grandma", "grandpa"},
    "delivery": {"delivery", "redelivery", "package", "parcel", "courier", "usps", "fedex", "dhl"},
    "job": {"job", "hiring", "recruiter", "salary", "employment", "vacancy"},
    "prize": {"prize", "winner", "won", "win", "lottery", "jackpot", "congratulations"},
    "bank": {"bank", "banking", "account", "debit", "credit", "transaction", "interac"},
}


def explain(text, reasons):
    words = set(re.findall(r"\w+", text.lower()))
    counts = {kind: len(words & clues) for kind, clues in scam_words.items()}
    best = max(counts, key=counts.get)
    if counts[best]:
        print(f"Likely scam: {best}")
    print("Because of: " + ", ".join(reasons))
