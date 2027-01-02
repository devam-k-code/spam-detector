import argparse
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

from data import load
from explain import explain, scam_category
from model import SpamDetector, format_score

parser = argparse.ArgumentParser()
parser.add_argument("messages")
parser.add_argument("--csv")
parser.add_argument("--json", metavar="FILE")
parser.add_argument("--split", type=Path, metavar="DIR")
parser.add_argument("--explain", action="store_true")
parser.add_argument("--review", action="store_true")
parser.add_argument("--sms-backup", action="store_true")
parser.add_argument("--monthly", action="store_true")
parser.add_argument("--since", type=date.fromisoformat, metavar="YYYY-MM-DD")
parser.add_argument("--until", type=date.fromisoformat, metavar="YYYY-MM-DD")
args = parser.parse_args()

if (args.since or args.until) and not args.sms_backup:
    parser.error("--since and --until require --sms-backup")
if args.since and args.until and args.since > args.until:
    parser.error("--since cannot be after --until")

if args.monthly and not args.sms_backup:
    parser.error("--monthly requires --sms-backup")

months = {}
if args.sms_backup:
    lines = []
    for i, sms in enumerate(ET.parse(args.messages).findall("sms"), 1):
        body = sms.get("body", "")
        if sms.get("type") != "1" or not body.strip():
            continue
        stamp = sms.get("date", "")
        if (args.since or args.until or args.monthly) and stamp.isdecimal():
            day = datetime.fromtimestamp(int(stamp) // 1000, UTC).date()
            if (args.since and day < args.since) or (args.until and day > args.until):
                continue
            if args.monthly:
                months[i] = day.strftime("%Y-%m")
        elif args.since or args.until:
            continue
        display = sms.get("readable_date")
        if not display or display == "null":
            display = stamp
            if stamp.isdecimal():
                display = datetime.fromtimestamp(int(stamp) / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC")
        lines.append((i, body, f"{sms.get('address', '')}  {display}  "))
else:
    with open(args.messages, encoding="utf-8") as file:
        lines = [(i, line.rstrip("\n"), "") for i, line in enumerate(file, 1) if line.strip()]

spam = []
review = []
rows = []
monthly = {}
groups = {"Spam": [], "Not sure": [], "Not spam": []}
if lines:
    messages = [text.strip() for _, text, _ in lines]
    detector = SpamDetector().fit(*load("sms.tsv", "newer.tsv", "made_up.tsv"))
    for (number, text, prefix), score in zip(lines, detector.score(messages)):
        if score > detector.limit:
            spam.append((score, prefix + text.strip(), text.strip()))
            verdict = "Spam"
        elif score >= detector.limit - 0.10:
            verdict = "Not sure"
            if args.review:
                review.append((score, number, prefix + text.strip()))
        else:
            verdict = "Not spam"
        if number in months:
            counts = monthly.setdefault(months[number], Counter())
            counts[verdict] += 1
        if args.split:
            groups[verdict].append(text)
        if args.csv or args.json:
            rows.append((number, text, score, verdict, detector.reasons(text.strip())))

if args.split:
    args.split.mkdir(parents=True, exist_ok=True)
    for verdict, texts in groups.items():
        name = verdict.lower().replace(" ", "-") + ".txt"
        with (args.split / name).open("w", encoding="utf-8") as file:
            for text in texts:
                print(text, file=file)

if args.csv:
    with open(args.csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["line", "message", "score", "verdict", "reasons"])
        for number, text, score, verdict, reasons in rows:
            writer.writerow([number, text, format_score(score), verdict, ", ".join(reasons)])

if args.json:
    with open(args.json, "w", encoding="utf-8") as file:
        for number, text, score, verdict, reasons in rows:
            row = {
                "line": number,
                "message": text,
                "score": float(score),
                "verdict": verdict,
                "reasons": reasons,
                "category": scam_category(text) if verdict == "Spam" else None,
            }
            print(json.dumps(row, ensure_ascii=False), file=file)

for score, display, text in sorted(spam, reverse=True):
    print(f"{format_score(score)}  {display}")
    if args.explain:
        explain(text, detector.reasons(text))
print(f"Spam: {len(spam)}")
if args.review:
    print(f"\nNot sure: {len(review)}")
    for score, number, text in sorted(review, key=lambda row: row[0], reverse=True):
        print(f"{format_score(score)}  line {number}  {text}")

if args.monthly:
    print("\nMonth (UTC)  Received  Spam  Not sure  Spam %")
    for month, counts in sorted(monthly.items()):
        total = counts.total()
        flagged = counts["Spam"]
        print(f"{month}  {total}  {flagged}  {counts['Not sure']}  {flagged / total:.1%}")
