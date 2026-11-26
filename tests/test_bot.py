import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dealbot import bot
from dealbot.config import Settings
from dealbot.db import Database
from dealbot.extractor import Extraction
from dealbot.models import Listing
from dealbot.pricing import FairPrice
from dealbot.schemas import LaptopFeatures

OWNER, STRANGER = 1, 99


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


class World:
    """A bot wired to fakes, recording everything that would cost money or reach a user."""

    def __init__(self, tmp_path, listings=None, live=True, **cfg):
        self.fetches = 0
        self.listings = listings if listings is not None else [Listing("1", "MacBook Air M2 8GB", 4800.0, url="https://c/1")]
        base = replace(Settings(), allowed_chat_ids=frozenset({OWNER}), check_cooldown_sec=300, max_watches_per_chat=2,
                       check_max_items=30, daily_item_budget=150, schedule_enabled=False)
        self.clock = Clock()
        self.deps = bot.Deps(
            db=Database(tmp_path / "t.sqlite"), fetch=self.fetch,
            extract=lambda l: Extraction(features=LaptopFeatures(listing_type="laptop"), ok=True),
            model_for=lambda c: SimpleNamespace(predict=lambda row: FairPrice(8000.0, 6500.0, 9500.0)),
            cfg=replace(base, **cfg), live=live, clock=self.clock)
        self.context = SimpleNamespace(application=SimpleNamespace(bot_data={"deps": self.deps}),
                                       bot=SimpleNamespace(send_message=AsyncMock()))

    def fetch(self, watch, max_items):
        self.fetches += 1
        return self.listings

    def say(self, text, chat_id=OWNER):
        message = SimpleNamespace(text=text, reply_text=AsyncMock())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message, effective_message=message)
        command = text.split()[0].lstrip("/").split("@")[0]
        asyncio.run(getattr(bot, f"{command}_cmd")(update, self.context))
        return [c.args[0] for c in message.reply_text.await_args_list]

    @property
    def sent(self):
        return [c.kwargs for c in self.context.bot.send_message.await_args_list]


@pytest.mark.parametrize("text,expected", [
    ('/watch "MacBook Air M2" 6000', ("MacBook Air M2", 6000, None)),
    ("/watch MacBook Air M2 6000", ("MacBook Air M2", 6000, None)),
    ("/watch “MacBook Air M2” 6000", ("MacBook Air M2", 6000, None)),          # curly quotes from a phone keyboard
    ("/watch@MyDealBot ThinkPad 4,500", ("ThinkPad", 4500, None)),
    ('/watch "ThinkPad X1" 5k 25%', ("ThinkPad X1", 5000, 0.25)),
    ("/watch ThinkPad HK$5,000 30%", ("ThinkPad", 5000, 0.30)),
    ('/watch "Dell XPS 13 9310" 3000', ("Dell XPS 13 9310", 3000, None)),    # digits inside the keyword are fine
    ('/watch "unbalanced 5000', ("unbalanced", 5000, None)),
])
def test_parse_watch_args(text, expected):
    spec = bot.parse_watch_args(text)
    assert (spec.keyword, spec.max_price, spec.threshold) == expected


@pytest.mark.parametrize("text", ["/watch", "/watch MacBook", "/watch MacBook abc", "/watch MacBook 50",
                                  "/watch MacBook 6000 2%", "/watch MacBook 6000 95%", "/watch a 6000", "/watch MacBook 6000 x%"])
def test_parse_watch_args_rejects_with_a_helpful_message(text):
    with pytest.raises(ValueError):
        bot.parse_watch_args(text)


def test_strangers_can_do_nothing_and_learn_their_chat_id(tmp_path):
    w = World(tmp_path)
    for command in ('/watch "x y" 6000', "/list", "/check", "/help", "/stop 1", "/start"):
        reply = w.say(command, chat_id=STRANGER)
        assert "private demo bot" in reply[0] and str(STRANGER) in reply[0]
    assert w.deps.db.list_watches() == [] and w.fetches == 0


def test_owner_gets_help_on_start(tmp_path):
    assert "/watch" in World(tmp_path).say("/start")[0]


def test_watch_list_stop_flow_and_cap(tmp_path):
    w = World(tmp_path)
    assert "Watching #1" in w.say('/watch "MacBook Air M2" 6000')[0]
    assert "Watching #2" in w.say("/watch ThinkPad 4000 25%")[0]
    assert "already have 2" in w.say("/watch Dell 3000")[0]
    listing = w.say("/list")[0]
    assert 'MacBook Air M2" up to HK$6,000' in listing and "25%+ below" in listing
    assert w.say("/stop 1") == ["Removed."]
    assert w.say("/stop 1") == ["No watch with that id on your list."]
    assert "Usage" in w.say("/stop abc")[0]
    assert "Usage" in w.say("/watch nonsense")[0]


def test_check_delivers_a_deal_once_and_counts_spend(tmp_path):
    w = World(tmp_path)
    w.say('/watch "MacBook Air M2" 6000')
    replies = w.say("/check")
    assert len(w.sent) == 1 and w.sent[0]["parse_mode"] == "HTML" and w.sent[0]["chat_id"] == OWNER
    assert "MacBook Air M2 8GB" in w.sent[0]["text"] and "40% below fair price" in w.sent[0]["text"]
    assert any("1 new deal" in r for r in replies)
    assert w.deps.db.items_used_today() == 1
    w.clock.now += 301
    w.say("/check")
    assert len(w.sent) == 1                       # same listing, same price: not sent twice


def test_check_cooldown_protects_the_credit(tmp_path):
    w = World(tmp_path)
    w.say('/watch "MacBook Air M2" 6000')
    w.say("/check")
    assert "Please wait" in w.say("/check")[0]
    assert w.fetches == 1


def test_daily_budget_is_a_hard_ceiling(tmp_path):
    w = World(tmp_path, daily_item_budget=40)
    w.say('/watch "MacBook Air M2" 6000')
    w.deps.db.add_items_used(30)                  # 30 used + 30 wanted > 40
    assert "budget is used up" in w.say("/check")[0]
    assert w.fetches == 0


def test_replay_mode_is_free_and_ignores_the_budget(tmp_path):
    w = World(tmp_path, live=False, daily_item_budget=0)
    w.say('/watch "MacBook Air M2" 6000')
    w.say("/check")
    assert len(w.sent) == 1 and w.deps.db.items_used_today() == 0


def test_a_failed_telegram_send_is_retried_not_lost(tmp_path):
    w = World(tmp_path)
    w.say('/watch "MacBook Air M2" 6000')
    w.context.bot.send_message = AsyncMock(side_effect=RuntimeError("network"))
    w.say("/check")
    assert w.deps.db.already_alerted(1, "1", 4800.0) is False
    w.context.bot.send_message = AsyncMock()
    w.clock.now += 301
    w.say("/check")
    assert len(w.sent) == 1


def test_missing_model_is_explained_not_crashed(tmp_path):
    from dealbot.pricing import ModelNotTrainedError

    w = World(tmp_path)

    def no_model(category):
        raise ModelNotTrainedError("No trained model. Run: python -m scripts.train")

    w.deps.model_for = no_model
    w.say('/watch "MacBook Air M2" 6000')
    assert any("scripts.train" in r for r in w.say("/check"))
    assert w.fetches == 0


def test_error_handler_replies_politely():
    message = SimpleNamespace(reply_text=AsyncMock())
    asyncio.run(bot.on_error(SimpleNamespace(effective_message=message), SimpleNamespace(error=RuntimeError("x"))))
    assert "went wrong" in message.reply_text.await_args.args[0]


def test_application_registers_all_commands_and_scheduler_is_opt_in(tmp_path):
    from telegram.ext import CommandHandler

    w = World(tmp_path)
    app = bot.build_application(w.deps, "123456:TEST")
    names = {c for h in app.handlers[0] if isinstance(h, CommandHandler) for c in h.commands}
    assert names == {"start", "help", "watch", "list", "stop", "check"}
    assert len(app.job_queue.jobs()) == 0                       # off by default: no surprise scraping bills

    w2 = World(tmp_path, schedule_enabled=True, check_interval_min=1440)
    app2 = bot.build_application(w2.deps, "123456:TEST")
    assert len(app2.job_queue.jobs()) == 1
