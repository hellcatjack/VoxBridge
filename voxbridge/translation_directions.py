"""Shared capture and translation directions for the UI and WebSocket API."""

from typing import Any


DEFAULT_TRANSLATION_DIRECTION = "zh2en"
TRANSLATION_DIRECTIONS = {
    "zh2en": {
        "source_language": "Chinese",
        "target_language": "English",
        "label": "中文 -> 英文",
        "aliases": ("zh->en", "chinese->english", "中文->英文"),
    },
    "en2zh": {
        "source_language": "English",
        "target_language": "Chinese",
        "label": "英文 -> 中文",
        "aliases": ("en->zh", "english->chinese", "英文->中文"),
    },
    "ja2zh": {
        "source_language": "Japanese",
        "target_language": "Chinese",
        "label": "日文 -> 中文",
        "aliases": ("ja->zh", "japanese->chinese", "日文->中文", "日语->中文"),
    },
}
ASR_SOURCE_LANGUAGES = tuple(
    dict.fromkeys(config["source_language"] for config in TRANSLATION_DIRECTIONS.values())
)


def normalize_translation_direction(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    for direction, config in TRANSLATION_DIRECTIONS.items():
        if value == direction or value in config["aliases"]:
            return direction
    return DEFAULT_TRANSLATION_DIRECTION
