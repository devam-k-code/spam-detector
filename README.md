# spam-detector

This is a learning project.

This code is a spam detector for text messages. You give it a message, and it says if it's spam and which words gave it away. It learns from about 5,400 real messages.

```
$ python check.py "URGENT! You have won a £1000 prize, call 09061701461 to claim"
Spam (score 1.00, limit 0.69)
Likely scam: prize
Because of: a long number, an amount of money, won
```

## Results

Tested on 5,428 real messages, 791 of them spam:

| Method | Spam caught | Normal messages flagged |
| --- | --- | --- |
| Looking for words like "free" and "win" | 46.0% | 1.60% |
| Naive Bayes | 84.6% | 0.26% |
| This detector | 93.7% | 0.22% |

## What I found

Most of the real messages are from around 2011, and scams have changed a lot since then. So there's a second test with 40 made-up modern messages: fake deliveries, fake bank alerts, and normal ones like Uber and dentist texts.

| Trained on | Modern scams caught | Normal messages flagged |
| --- | --- | --- |
| 2011 messages only | 40% | 15% |
| + newer real scams | 60% | 20% |
| + 60 made-up examples | 85% | 0% |

With only the old messages it was bad at modern scams. It also flagged normal texts like flight updates, because in 2011 almost every message with a lot of numbers in it was spam.

Adding 60 made-up examples helped the most, but the 85% is probably too good. The examples and the test were made up the same way, and 20 scams is a small test. Real modern scams would be harder.

It still misses scams that sound like a normal person, like "Hi mum, this is my new number" or a fake wrong number. There's no link, price or phone number in those, so nothing looks wrong.

Repeats matter too. Spammers send the same message many times with a different phone number. If copies end up in both training and testing, the score looks better than it really is, so copies are always kept on the same side.

## How it works

- `data.py` loads the messages, removes repeats and groups the copies
- `model.py` has the detector. It swaps every link, price and number for a word like LINK or MONEY, then uses logistic regression on the words, word pairs and pieces of words. The pieces help with typos like "prescripiton"
- The limit for calling something spam is set so about 1 in 500 normal messages gets flagged. Losing a real message is worse than seeing one spam
- `evaluate.py` runs the tests above. Every message is tested by a model that never saw it
- For spam, `check.py` shows the scam type with the most different matching words. Ties go to the first type in this list — family member, delivery, job, prize, bank. If no words match, it leaves out the type. These lists don't affect the score.

## Running it

Needs Python 3.12 or newer.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Check a message:

```
python check.py "your package is on hold, pay here"
```

If the score is above the limit, you get `Spam`. At the limit or up to 0.10 below it, you get `Not sure`. Anything lower is `Not spam`.

Add `--why-not` to see which words lowered the score most for `Not spam` or `Not sure`. If no words lowered it, there's no extra line.

Add `--similar` to see the three closest training messages, their labels and their cosine similarity scores. It ignores copies, even if the case or spacing changed. The scores compare words and word pairs. They don't tell you how likely a message is to be spam.

To check several messages, run `python check.py`. It trains once, then asks for one message at a time. Press Enter on an empty line to stop.

To check a file, put one message per line in a UTF-8 text file:

```
python scan.py messages.txt
```

It skips blank lines and prints only spam, highest score first. The last line tells you how many messages it flagged.

Run `python scan.py messages.txt --explain` to see the strongest reasons under each spam message. It shows the likely scam type when a word matches, just like `check.py`.

Run `python scan.py messages.txt --review` to also see `Not sure` messages in a separate section. It shows their count and lists them highest score first, with the original line numbers.

Run `python scan.py messages.txt --csv results.csv` to also save every message in file order. The CSV includes the original line number, message, score, verdict and reasons.

Run `python scan.py messages.txt --json results.jsonl` to save the same fields as one JSON object per line. Reasons are a list. The category is `null` unless the message is spam and a scam type matches. Newlines in a text from an SMS backup are saved as `\n`.

Run `python scan.py messages.txt --split results` to save messages in `spam.txt`, `not-sure.txt` and `not-spam.txt` in the `results` folder. Each file keeps the original order and repeats. If nothing matches, the file is empty.

Run `python scan.py --sms-backup backup.xml` for an Android SMS Backup & Restore file. It checks only received texts and prints the sender and date with each flagged text. It skips sent texts and MMS.

Run `python scan.py --sms-backup backup.xml --since 2024-01-01 --until 2024-01-31` to check both dates and the days between them in UTC. You can leave out either date. Counts and CSV rows use the same range. The displayed date can be in local time, so the filter uses the original timestamp and skips texts without one.

Run `python scan.py --sms-backup backup.xml --monthly` to see received texts, spam, `Not sure` counts and the spam percentage for each UTC month. Texts without a timestamp stay out of the monthly totals.

Run the evaluation:

```
python evaluate.py
```

It also compares training on 500, 1,000 and 2,500 messages per fold with using all the training messages. It prints some spam it missed and the normal messages it flagged.

Run `python evaluate.py --errors mistakes.csv` to save every missed scam and false alarm from the real messages. Each row has the message, its label (spam or ham), its score and the limit used in its test fold.

Run `python evaluate.py --review` to see how many scams and normal messages got each verdict. It shows how many more scams you could catch by checking the `Not sure` messages.

Run `python evaluate.py --thresholds` to compare false alarm targets of 1 in 100, 500 and 1,000 normal messages. It uses the same test scores each time. The actual false alarm rate can differ from the target.

Run `python evaluate.py --by-source` to see scams caught and false alarms for each file. Messages in both files count only in `sms.tsv`.

Run `python evaluate.py --by-length` to see how many messages were tested, scams caught and false alarms for each length range (1–40, 41–160 and over 160 characters).

Run `python evaluate.py --transfer` to train only on `sms.tsv` and test on `newer.tsv`. It shows scams caught, false alarms and how many newer messages it left out because they matched or closely resembled training messages.

Run the tests:

```
python -m pytest
```

## Data

| File | What it is |
| --- | --- |
| `sms.tsv` | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José María Gómez Hidalgo (CC BY 4.0) |
| `newer.tsv` | [SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1) by Sandhya Mishra and Devpriya Soni (CC BY 4.0). Only the messages that aren't in the first file, with smishing and spam both labelled spam |
| `made_up.tsv` | 60 made-up modern messages for training |
| `modern_test.tsv` | 40 made-up modern messages, only for testing |
