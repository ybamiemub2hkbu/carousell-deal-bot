"""Telegram front end. Handlers are thin: parse, guard, call the pipeline, reply.

    python -m dealbot.bot --replay data/listings_macbook-air_20261125.jsonl     # free: serves saved listings
    python -m dealbot.bot                                                       # live: every /check spends Apify credit

Guards that exist because a Telegram bot is public and the scraper costs money:
  * ALLOWED_CHAT_IDS: only listed chats can do anything (everyone else is told their chat id)
  * per-chat cooldown on /check, a cap on watches per chat, a cap on listings per scan
  * DAILY_ITEM_BUDGET: a hard daily ceiling on listings bought from the scraper
  * the scheduler is OFF unless SCHEDULE_ENABLED=1
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import shlex
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from .config import Settings, settings
from .db import Database
from .extractor import Extraction
from .messages import HELP_TEXT, WATCH_USAGE, format_deal, format_scan_summary, format_watch
from .models import Listing
from .pipeline import Fetch, Scan, check_watch, default_model_for, make_live_fetch, make_replay_fetch

log = logging.getLogger(__name__)

_CURLY = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
MIN_DISCOUNT, MAX_DISCOUNT = 0.05, 0.80


@dataclass
class Deps:
    db: Database
    fetch: Fetch
    extract: Callable[[Listing], Extraction]
    model_for: Callable[[str], Any]
    cfg: Settings
    live: bool = True                       # live fetches spend scraper credit; replay fetches do not
    clock: Callable[[], float] = time.time


@dataclass(frozen=True)
class WatchSpec:
    keyword: str
    max_price: float
    threshold: float | None


# ---------------------------------------------------------------------------- parsing
def _parse_price(token: str) -> float:
    cleaned = token.lower().replace("hk$", "").replace("$", "").replace(",", "")
    factor = 1000 if cleaned.endswith("k") else 1
    try:
        value = float(cleaned.rstrip("k")) * factor
    except ValueError:
        raise ValueError(f'"{token}" is not a price.\n{WATCH_USAGE}') from None
    if not 500 <= value <= 500_000:
        raise ValueError("The maximum price should be between HK$500 and HK$500,000.")
    return value


def parse_watch_args(text: str) -> WatchSpec:
    """'/watch "MacBook Air M2" 6000 25%' -> WatchSpec. Raises ValueError with a message fit to show the user."""
    body = text.partition(" ")[2] if text.lstrip().startswith("/") else text
    body = body.translate(_CURLY)          # phone keyboards turn " into curly quotes
    try:
        tokens = shlex.split(body)
    except ValueError:                     # unbalanced quote: fall back to plain words
        tokens = body.replace('"', "").replace("'", "").split()
    threshold = None
    if tokens and tokens[-1].endswith("%"):
        try:
            threshold = float(tokens.pop()[:-1]) / 100
        except ValueError:
            raise ValueError(f"I could not read that discount.\n{WATCH_USAGE}") from None
        if not MIN_DISCOUNT <= threshold <= MAX_DISCOUNT:
            raise ValueError(f"The minimum discount should be between {MIN_DISCOUNT:.0%} and {MAX_DISCOUNT:.0%}.")
    if len(tokens) < 2:
        raise ValueError(WATCH_USAGE)
    max_price = _parse_price(tokens.pop())
    keyword = " ".join(" ".join(tokens).split())
    if not 2 <= len(keyword) <= 60:
        raise ValueError("The search keyword should be 2 to 60 characters.")
    return WatchSpec(keyword, max_price, threshold)


# ---------------------------------------------------------------------------- guards
def _deps(context) -> Deps:
    return context.application.bot_data["deps"]


def authorized(handler):
    @functools.wraps(handler)
    async def wrapper(update, context):
        deps, chat_id = _deps(context), update.effective_chat.id
        if chat_id in deps.cfg.allowed_chat_ids:
            return await handler(update, context)
        log.warning("refused chat %s", chat_id)
        await update.message.reply_text(
            f"This is a private demo bot. Your chat id is {chat_id}; the owner can add it to ALLOWED_CHAT_IDS.")
    return wrapper


def budget_left(deps: Deps, wanted_items: int) -> bool:
    return not deps.live or deps.db.items_used_today() + wanted_items <= deps.cfg.daily_item_budget


# ---------------------------------------------------------------------------- delivery
async def deliver(bot, chat_id: int, watch: dict, scan: Scan, deps: Deps) -> None:
    """Send each deal, then record it as sent ONLY if Telegram accepted it."""
    for deal in scan.deals:
        try:
            await bot.send_message(chat_id=chat_id, text=format_deal(deal, watch), parse_mode="HTML")
        except Exception:
            log.exception("could not deliver a deal for watch %s", watch["id"])
            continue
        deps.db.mark_alerted(watch["id"], deal.listing.listing_id, deal.listing.price_hkd)


async def run_watches(bot, chat_id: int, watches: list[dict], deps: Deps) -> list[str]:
    summaries = []
    for watch in watches:
        scan = await asyncio.to_thread(check_watch, watch, db=deps.db, fetch=deps.fetch, extract=deps.extract,
                                       model_for=deps.model_for, max_items=deps.cfg.check_max_items)
        if deps.live:
            deps.db.add_items_used(scan.fetched)
        await deliver(bot, chat_id, watch, scan, deps)
        summaries.append(format_scan_summary(scan, watch))
    return summaries


# ---------------------------------------------------------------------------- handlers
async def start_cmd(update, context):
    deps, chat_id = _deps(context), update.effective_chat.id
    if chat_id in deps.cfg.allowed_chat_ids:
        await update.message.reply_text(HELP_TEXT)
    else:
        await update.message.reply_text(
            f"This is a private demo bot. Your chat id is {chat_id}; the owner can add it to ALLOWED_CHAT_IDS.")


@authorized
async def help_cmd(update, context):
    await update.message.reply_text(HELP_TEXT)


@authorized
async def watch_cmd(update, context):
    deps, chat_id = _deps(context), update.effective_chat.id
    try:
        spec = parse_watch_args(update.message.text or "")
    except ValueError as exc:
        await update.message.reply_text(str(exc))
        return
    if len(deps.db.list_watches(chat_id)) >= deps.cfg.max_watches_per_chat:
        await update.message.reply_text(
            f"You already have {deps.cfg.max_watches_per_chat} watches. Remove one with /stop <id> first.")
        return
    threshold = spec.threshold if spec.threshold is not None else 0.20
    watch_id = deps.db.add_watch(chat_id, spec.keyword, spec.max_price, "laptop", threshold)
    await update.message.reply_text(f"Watching #{watch_id}: {format_watch(deps.db.list_watches(chat_id)[-1])}\nUse /check to scan now.")


@authorized
async def list_cmd(update, context):
    watches = _deps(context).db.list_watches(update.effective_chat.id)
    await update.message.reply_text("\n".join(format_watch(w) for w in watches) if watches
                                    else 'No watches yet. Try: /watch "MacBook Air M2" 6000')


@authorized
async def stop_cmd(update, context):
    parts = (update.message.text or "").split()
    if len(parts) != 2 or not parts[1].lstrip("#").isdigit():
        await update.message.reply_text("Usage: /stop 2   (see /list for ids)")
        return
    removed = _deps(context).db.remove_watch(update.effective_chat.id, int(parts[1].lstrip("#")))
    await update.message.reply_text("Removed." if removed else "No watch with that id on your list.")


@authorized
async def check_cmd(update, context):
    deps, chat_id = _deps(context), update.effective_chat.id
    watches = deps.db.list_watches(chat_id)
    if not watches:
        await update.message.reply_text('No watches yet. Try: /watch "MacBook Air M2" 6000')
        return
    last = context.application.bot_data.setdefault("last_check", {})
    wait = deps.cfg.check_cooldown_sec - (deps.clock() - last.get(chat_id, -1e12))
    if wait > 0:
        await update.message.reply_text(f"Please wait {int(wait) + 1}s before the next check (each one spends scraper credit).")
        return
    if not budget_left(deps, len(watches) * deps.cfg.check_max_items):
        await update.message.reply_text("The daily scraping budget is used up. Checks resume tomorrow (UTC).")
        return
    last[chat_id] = deps.clock()
    await update.message.reply_text(f"Checking {len(watches)} watch(es)... this can take up to a minute.")
    for line in await run_watches(context.bot, chat_id, watches, deps):
        await update.message.reply_text(line)


async def scheduled_check(context):
    """Runs only when SCHEDULE_ENABLED=1. Same pipeline, same guards."""
    deps = context.application.bot_data["deps"]
    by_chat: dict[int, list[dict]] = {}
    for watch in deps.db.list_watches():
        if watch["chat_id"] in deps.cfg.allowed_chat_ids:
            by_chat.setdefault(watch["chat_id"], []).append(watch)
    for chat_id, watches in by_chat.items():
        if not budget_left(deps, len(watches) * deps.cfg.check_max_items):
            log.warning("scheduled check skipped for chat %s: daily scraping budget used up", chat_id)
            continue
        try:
            await run_watches(context.bot, chat_id, watches, deps)
        except Exception:
            log.exception("scheduled check failed for chat %s", chat_id)


async def on_error(update, context):
    log.error("unhandled error", exc_info=context.error)
    message = getattr(update, "effective_message", None)
    if message is not None:
        await message.reply_text("Something went wrong on my side. The error has been logged.")


# ---------------------------------------------------------------------------- wiring
def build_application(deps: Deps, token: str):
    from telegram.ext import ApplicationBuilder, CommandHandler

    app = ApplicationBuilder().token(token).build()
    app.bot_data["deps"] = deps
    for name, handler in (("start", start_cmd), ("help", help_cmd), ("watch", watch_cmd), ("list", list_cmd),
                          ("stop", stop_cmd), ("check", check_cmd)):
        app.add_handler(CommandHandler(name, handler))
    app.add_error_handler(on_error)
    if deps.cfg.schedule_enabled:
        if app.job_queue is None:
            log.warning('SCHEDULE_ENABLED is set but the job queue is missing: pip install "python-telegram-bot[job-queue]"')
        else:
            app.job_queue.run_repeating(scheduled_check, interval=deps.cfg.check_interval_min * 60, first=120)
            log.info("scheduler ON: every %s min", deps.cfg.check_interval_min)
    return app


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", nargs="+", help="serve these saved listings instead of calling the scraper")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)    # httpx logs full URLs, and Telegram URLs contain the bot token
    if not settings.telegram_token:
        sys.exit("TELEGRAM_BOT_TOKEN not found. Create a bot with @BotFather and put the token in keys/.env")

    from .extractor import extract_features, make_client

    client = make_client()
    replay = args.replay or ([settings.replay_file] if settings.replay_file else None)
    deps = Deps(db=Database(settings.db_path),
                fetch=make_replay_fetch(replay) if replay else make_live_fetch(),
                extract=lambda listing: extract_features(listing, client=client),
                model_for=default_model_for, cfg=settings, live=not replay)
    if not settings.allowed_chat_ids:
        log.warning("ALLOWED_CHAT_IDS is empty: send /start to the bot to see your chat id, add it to keys/.env, restart")
    log.info("mode: %s", "REPLAY (no scraper spend)" if replay else "LIVE (each scan spends Apify credit)")
    build_application(deps, settings.telegram_token).run_polling()


if __name__ == "__main__":
    main()
