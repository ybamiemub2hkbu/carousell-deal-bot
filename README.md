# Carousell HK laptop deal bot

Scrape Carousell HK listings, let a vision-language model turn messy text and photos into structured features,
estimate a fair price with a hedonic model, and alert on Telegram when a listing is clearly underpriced.

## Status

| Piece | State                                              |
|---|----------------------------------------------------|
| Scraping (Apify), VLM extraction (DeepInfra, Qwen3-VL), SQLite storage, spend guards | works on live APIs (20-listing trial)              |
| Title pre-filter for buy-back and repair ads, chip-generation parser, local-photo fallback | done, tested on your real titles                   |
| Price model, cross-validated ablation, training script (`scripts/train.py`) | done,  trained on 244 rows of data                 |
| Telegram bot, pipeline, alert messages, optional scheduler | done; **runs in Telegram** |

## Setup

Run these one at a time. Do not paste trailing `# comments`: zsh passes them to the program as arguments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p keys
python -m pytest -q
python -m scripts.check_setup
```

Keys go in `keys/.env` (git-ignored), one `NAME=value` per line, no spaces around `=`. See `.env.example` for every setting.

## 1. Collect the training set (the only big spend)

Never pull sorted by price: it would over-sample cheap listings and bias the model. Each file gets a new name,
and an existing pull is never overwritten.

```bash
python -m scripts.collect "MacBook Air" --max-items 150 --price-min 2000
python -m scripts.collect "MacBook Air" --max-items 50 --price-min 2000 --sort recent
python -m scripts.collect "MacBook Pro" --max-items 100 --price-min 2000
```

About 300 listings, roughly $2.07 at $6.90 per 1,000. Then extract features (re-runnable: only new listings are paid for):

```bash
python -m scripts.extract data/listings_*.jsonl
```

## 2. Train

```bash
python -m scripts.train data/features_laptop.csv --ols
```

Prints how many listings each filter removed, a cross-validated comparison (naive median, ridge, gradient boosting) across four
feature sets (`specs`, `+label`, `+text`, `+photos`), what each information source adds, and an OLS table
("each doubling of RAM changes the asking price by X%"). It refuses to train on fewer than 60 usable listings. 300+ is the target.

## 3. Run the bot

1. In Telegram, message @BotFather, send `/newbot`, and put the token in `keys/.env` as `TELEGRAM_BOT_TOKEN=...`.
2. Start in replay mode, which serves your saved listings and costs nothing:

```bash
python -m dealbot.bot --replay data/listings_*.jsonl
```

3. Send `/start` to your bot. It replies with your chat id. Add `ALLOWED_CHAT_IDS=<that id>` to `keys/.env`, stop the bot with Ctrl-C, start it again.
4. Try `/watch "MacBook Air M2" 6000` and `/check`.

Live mode (`python -m dealbot.bot`) makes every `/check` spend Apify credit. Guards: allowed chats only, 5-minute
cooldown, 3 watches per chat, 30 listings per scan, `DAILY_ITEM_BUDGET`, and the scheduler stays off unless `SCHEDULE_ENABLED=1`.

## Budget (Apify $5 total)

| Step | Listings | Approx. cost |
|---|---|---|
| First trial (done) | 20 | $0.14 |
| Training pulls above | ~300 | $2.07 |
| Left for live demos | ~350 | $2.4, about 10 live `/check` runs at 30 listings and 1 watch |

DeepInfra is not the constraint: extraction measured about $0.54 per 1,000 listings.

## What the first 20 real listings taught us

- 4 of 20 were buy-back or repair ads with meaningless prices (HK$5,555 to HK$34,888). `prefilter.py` catches them from the title alone.
- Chip generation is the strongest price driver (M1 about HK$3k, M2 about HK$5.5k, M4 about HK$7.8k, M5 about HK$9k) but the VLM's
  `cpu_tier` lumps all Apple chips together. `cpu.py` parses the generation deterministically.
- DeepInfra could not download the photos of 2 of 20 listings, both posted the previous day. `images.py` fetches them locally as a fallback.
- Qwen3-VL-30B extracted all 20 listings; Ling-3.0-flash-VL failed on 8 and spent about 2,600 output tokens per listing on reasoning.

## Layout

```
dealbot/
  models.py      Listing record + normaliser (drops seller identity)
  fetcher.py     fetch_listings()  <- generic seam, swap the source here
  prefilter.py   title rules for buy-back / repair ads (no VLM call)
  schemas.py     LaptopFeatures    <- laptop-specific contract (VLM output = model input)
  prompts.py     VLM prompt (English + Cantonese/HK terms)
  extractor.py   extract_features(): url photos -> local photos -> text only, never raises
  images.py      local photo download as base64 JPEG
  cpu.py         chip vendor + generation, release year from text
  pricing.py     hedonic model, cross-validation, ablation, OLS report
  alerts.py      evaluate_deal(): budget AND discount, scam/placeholder guards
  pipeline.py    one watch -> deals (fetch, cached extraction, price, dedupe)
  messages.py    alert and help texts (Telegram HTML, escaped)
  bot.py         Telegram handlers, guards, optional scheduler
  db.py          SQLite: watches, feature cache, per-watch alert history, daily usage
  costs.py       price tables + spend caps
scripts/         check_setup, collect, extract, train, compare_models
tests/           offline unit tests (no network, no keys)
```

## Limits worth stating in the presentation

- Asking prices are not sale prices: "fair price" means "typical asking price of comparable listings".
- The model is only as good as the training set. A MacBook-heavy set gives wide error bands on other brands.
- Photos are one input among several; whether they improve the price model is measured, not assumed.
- Carousell's terms prohibit automated access. This is small-scale, non-commercial, university use through a managed scraper, which does
  not make it permitted. Read the terms yourselves, keep volumes small, and do not share the data.

## Data handling

Only listing fields needed for pricing are stored; seller names, usernames and coordinates are dropped at
normalisation. `data/raw_sample.json` contains raw seller data: it is git-ignored, so delete it when you are done.

## Authors

- Yussif BAMIE MUBASHIR ([@ybamiemub2hkbu](https://github.com/ybamiemub2hkbu))
- Mirza Shaimardanov ([@mirzuKHAN](https://github.com/mirzuKHAN))
