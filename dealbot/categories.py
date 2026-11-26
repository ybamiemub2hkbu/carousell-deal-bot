"""Category registry: the single place where "laptop" is defined.

Adding phones = add PhoneFeatures (schema) + a prompt + a trained model, then register it here.
The bot, scheduler, fetcher and alert logic never mention a category by name.
"""
from dataclasses import dataclass
from pathlib import Path


from .config import MODEL_DIR
from .prompts import LAPTOP_SYSTEM_PROMPT
from .schemas import LaptopFeatures


@dataclass(frozen=True)
class Category:
    name: str
    feature_schema: type
    system_prompt: str
    model_path: Path
    default_threshold: float = 0.20


CATEGORIES = {
    "laptop": Category(
        name="laptop",
        feature_schema=LaptopFeatures,
        system_prompt=LAPTOP_SYSTEM_PROMPT,
        model_path=MODEL_DIR / "laptop_price_model.joblib",
    ),
}


def get_category(name: str) -> Category:
    try:
        return CATEGORIES[name]
    except KeyError:
        raise KeyError(f"Unknown category {name!r}; registered: {sorted(CATEGORIES)}") from None
