"""Verify keys and connectivity BEFORE spending credit.

    python -m scripts.check_setup

Never prints a key. The live checks are free (Apify) or ~$0.00001 (DeepInfra).
"""
import importlib
import sys

from dealbot.config import LOADED_ENV_FILES, ROOT, settings
from dealbot.extractor import make_client


def _state(value: str) -> str:
    return f"found ({len(value)} characters)" if value else "MISSING"


def _first_line(exc: Exception) -> str:
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0] if lines else ''}"


def main() -> int:
    ok = True
    files = [str(p.relative_to(ROOT)) for p in LOADED_ENV_FILES]
    print("env files loaded :", ", ".join(files) if files else "NONE (expected keys/.env)")
    print("APIFY_TOKEN      :", _state(settings.apify_token))
    print("DEEPINFRA_TOKEN  :", _state(settings.deepinfra_key))
    print("VLM model        :", settings.vlm_model)
    print("Apify actor      :", settings.apify_actor, f"(per-run cap ${settings.apify_max_charge_usd})")
    ok = bool(settings.apify_token and settings.deepinfra_key)
    if settings.apify_token and not settings.apify_token.startswith("apify_api_"):
        print("  note: Apify tokens normally start with apify_api_; check you copied the API token")

    for module in ("pydantic", "openai", "apify_client"):
        try:
            importlib.import_module(module)
        except ImportError:
            print(f"{module:17}: NOT INSTALLED -> run: pip install -r requirements.txt")
            ok = False
    if not ok:
        print("\nFix the items above, then run this again.")
        return 1

    try:
        from apify_client import ApifyClient

        user = ApifyClient(settings.apify_token).user().get()
        name = user.get("username") if isinstance(user, dict) else getattr(user, "username", None)
        print(f"Apify            : token accepted (account: {name or 'unknown'})")
    except Exception as exc:
        print(f"Apify            : FAILED -> {_first_line(exc)}")
        ok = False

    try:
        reply = make_client().chat.completions.create(
            model=settings.vlm_model, temperature=0, max_tokens=5,
            messages=[{"role": "user", "content": "Reply with the single word: ok"}])
        print(f"DeepInfra        : {settings.vlm_model} replied {reply.choices[0].message.content!r}")
    except Exception as exc:
        print(f"DeepInfra        : FAILED -> {_first_line(exc)}")
        ok = False

    print("\nAll good: you can run the first collection." if ok else "\nSomething failed: see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
