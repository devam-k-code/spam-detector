# tests the detector and prints the numbers in the README
import argparse
import csv

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from data import group_similar, load, load_real
from model import SpamDetector, make_model, normal_scores

SPAM_WORDS = {"free", "win", "won", "prize", "claim", "urgent", "txt", "cash"}


def show(name, is_spam, flagged):
    caught = flagged[is_spam].mean()
    false_alarms = flagged[~is_spam].mean()
    print(f"{name:32} caught {caught:6.1%}   false alarms {false_alarms:6.2%}")


def test_real(texts, is_spam, extra_texts, extra_is_spam, thresholds=False, errors=None,
              review=False):
    # split into 5 parts, test on each part after training on the other 4
    word_list = np.array([bool(SPAM_WORDS & set(text.lower().split())) for text in texts])
    bayes = np.zeros(len(texts), dtype=bool)
    detector = np.zeros(len(texts), dtype=bool)
    if review:
        unsure = np.zeros(len(texts), dtype=bool)
    if errors:
        scores = np.zeros(len(texts))
        limits = np.zeros(len(texts))
    smaller = {size: np.zeros(len(texts), dtype=bool) for size in (500, 1000, 2500)}
    rng = np.random.default_rng(1)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=1)
    if thresholds:
        results = {n: np.zeros(len(texts), dtype=bool) for n in (100, 500, 1000)}
    groups = group_similar(np.append(texts, extra_texts))
    extra_groups = groups[len(texts):]
    for train, test in split.split(texts, is_spam, groups[:len(texts)]):
        keep = ~np.isin(extra_groups, groups[test])
        train_texts = np.append(texts[train], extra_texts[keep])
        train_is_spam = np.append(is_spam[train], extra_is_spam[keep])
        if review:
            model = SpamDetector().fit(train_texts, train_is_spam)
            scores = model.score(texts[test])
            detector[test] = scores > model.limit
            unsure[test] = ~detector[test] & (scores >= model.limit - 0.10)
            continue
        if thresholds:
            normal = normal_scores(train_texts, train_is_spam)
            model = make_model().fit(train_texts, train_is_spam)
            scores = model.predict_proba(texts[test])[:, 1]
            for n, flagged in results.items():
                flagged[test] = scores > np.quantile(normal, 1 - 1 / n)
            continue
        simple = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=0.1))
        bayes[test] = simple.fit(texts[train], is_spam[train]).predict(texts[test])
        model = SpamDetector().fit(train_texts, train_is_spam)
        if errors:
            scores[test] = model.score(texts[test])
            limits[test] = model.limit
            detector[test] = scores[test] > model.limit
        else:
            detector[test] = model.is_spam(texts[test])
        # Shuffle once so each larger sample includes the smaller ones.
        order = rng.permutation(len(train_texts))
        for size, flagged in smaller.items():
            sample = order[:size]
            model = SpamDetector().fit(train_texts[sample], train_is_spam[sample])
            flagged[test] = model.is_spam(texts[test])
    if review:
        return detector, unsure
    if thresholds:
        return results
    if errors:
        with open(errors, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["message", "actual", "score", "limit"])
            for i in np.flatnonzero(detector != is_spam):
                writer.writerow([texts[i], "spam" if is_spam[i] else "ham", scores[i], limits[i]])
    return word_list, bayes, detector, smaller


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--thresholds", action="store_true")
    options.add_argument("--review", action="store_true")
    options.add_argument("--by-source", action="store_true")
    options.add_argument("--by-length", action="store_true")
    options.add_argument("--transfer", action="store_true")
    options.add_argument("--errors", metavar="FILE")
    args, _ = parser.parse_known_args()
    texts, is_spam = load_real()
    if args.transfer:
        train, labels = load("sms.tsv")
        split = len(train)
        groups = group_similar(texts)
        keep = ~np.isin(groups[split:], groups[:split])
        newer = texts[split:][keep]
        spam = is_spam[split:][keep]
        # Count exact copies too, since load_real already removed them.
        excluded = len(load("newer.tsv")[0]) - len(newer)
        flagged = np.zeros(len(newer), dtype=bool)
        if len(newer):
            flagged = SpamDetector().fit(train, labels).is_spam(newer)
        print(f"sms.tsv -> newer.tsv: caught {flagged[spam].sum()}/{spam.sum()} spam, "
              f"flagged {flagged[~spam].sum()}/{(~spam).sum()} normal messages, "
              f"excluded {excluded}")
        return
    extra = load("made_up.tsv")
    print(f"{len(texts)} real messages, {is_spam.sum()} spam")
    if args.review:
        flagged, unsure = test_real(texts, is_spam, *extra, review=True)
        for name, rows in (("Spam", flagged), ("Not sure", unsure),
                           ("Not spam", ~(flagged | unsure))):
            print(f"{name}: scams {rows[is_spam].sum()}, normal messages {rows[~is_spam].sum()}")
        print(f"Extra scams a reviewer could catch: {unsure[is_spam].sum()}")
        return
    if args.thresholds:
        print("False alarm targets:")
        for n, flagged in test_real(texts, is_spam, *extra, thresholds=True).items():
            print(f"1 in {n}: caught {flagged[is_spam].sum()}/{is_spam.sum()} spam, "
                  f"flagged {flagged[~is_spam].sum()}/{(~is_spam).sum()} normal messages")
        return
    word_list, bayes, detector, smaller = test_real(texts, is_spam, *extra, errors=args.errors)
    if args.by_length:
        lengths = np.array([len(text) for text in texts])
        for name, rows in (("1-40", (lengths >= 1) & (lengths <= 40)),
                           ("41-160", (lengths > 40) & (lengths <= 160)),
                           ("over 160", lengths > 160)):
            spam = is_spam[rows]
            flagged = detector[rows]
            print(f"{name} characters (n={len(spam)}): caught {flagged[spam].sum()}/{spam.sum()} spam, "
                  f"flagged {flagged[~spam].sum()}/{(~spam).sum()} normal messages")
        return
    if args.by_source:
        # load_real keeps the first copy in file order.
        split = len(load("sms.tsv")[0])
        for name, rows in (("sms.tsv", slice(split)), ("newer.tsv", slice(split, None))):
            spam = is_spam[rows]
            flagged = detector[rows]
            print(f"{name}: caught {flagged[spam].sum()}/{spam.sum()} spam, "
                  f"flagged {flagged[~spam].sum()}/{(~spam).sum()} normal messages")
        return
    show("Word list", is_spam, word_list)
    show("Naive Bayes", is_spam, bayes)
    show("This detector", is_spam, detector)

    print("\nTraining messages per fold:")
    for size, flagged in smaller.items():
        show(str(size), is_spam, flagged)
    show("All training messages", is_spam, detector)

    print("\nSome spam it missed:")
    for text in texts[is_spam & ~detector][:8]:
        print("  " + text[:100])
    print("\nNormal messages it flagged:")
    for text in texts[~is_spam & detector]:
        print("  " + text[:100])

    new_texts, new_is_spam = load("modern_test.tsv")
    print(f"\n{len(new_texts)} made-up modern messages, {new_is_spam.sum()} spam")
    for name, files in (("2011 messages only", ["sms.tsv"]),
                        ("+ newer real scams", ["sms.tsv", "newer.tsv"]),
                        ("+ made-up examples", ["sms.tsv", "newer.tsv", "made_up.tsv"])):
        flagged = SpamDetector().fit(*load(*files)).is_spam(new_texts)
        show(name, new_is_spam, flagged)
    print("\nWrong with everything added:")
    for text in new_texts[flagged != new_is_spam]:
        print("  " + text[:100])


if __name__ == "__main__":
    main()
