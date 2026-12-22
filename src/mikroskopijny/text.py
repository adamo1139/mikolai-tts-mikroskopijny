"""Adapted from mikolai-tts-tyci. Fixed local Polish phonemizer, compatible annotation IDs."""

import hashlib
import json
from dataclasses import dataclass

from . import wymowa
from .wymowa.symbols import BOS, EOS, PHONE_SET, PHONES, SP, SYMBOLS, UNK

FRONTEND_VERSION = wymowa.VERSION
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}


class NothingToPronounce(ValueError):
    """The text has no word, number or letter to say: only marks, emoji and the like."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple
    unknown: tuple  # phones outside the inventory (should never happen with wymowa)

    def __len__(self):
        return len(self.ids)


def frontend_identity():
    return {
        "frontend_version": FRONTEND_VERSION,
        "phonemizer": "wymowa",
        "language": "pl",
        "symbols": list(SYMBOLS),
    }


def frontend_fingerprint():
    return hashlib.sha256(
        json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def tokenize(pieces):
    """Token sequence from ``(is_punctuation, value)`` pieces, where a text
    piece's value is a list of words, each a list of ``(phone, stress)``.
    Pure function (testable without the phonemizer)."""
    symbols, stress, unknown = [BOS], [0], []
    for punctuation, value in pieces:
        if punctuation:
            if symbols[-1] != value:  # collapse repeats such as "!!"
                symbols.append(value)
                stress.append(0)
            continue
        for word in value:
            if symbols[-1] in PHONE_SET or symbols[-1] == UNK:
                symbols.append(SP)
                stress.append(0)
            for phone, level in word:
                if phone not in PHONE_SET:
                    unknown.append(phone)
                    phone = UNK
                symbols.append(phone)
                stress.append(level)
    symbols.append(EOS)
    stress.append(0)
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(
        tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(stress), tuple(unknown)
    )


def phonemize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    return tokenize(wymowa.pieces(text))
