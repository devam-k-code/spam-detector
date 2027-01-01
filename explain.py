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
    for kind, clues in scam_words.items():
        if words & clues:
            print(f"Likely scam: {kind}")
            break
    print("Because of: " + ", ".join(reasons))
