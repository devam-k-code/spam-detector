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
- `check.py` checks messages you type. For spam, it guesses the scam type from word lists. It shows the first match and leaves the type out if no words match.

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

To check several messages, run `python check.py`. It trains once, then asks for one message at a time. Press Enter on an empty line to stop.

Get the numbers above (takes about 20 seconds):

```
python evaluate.py
```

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
