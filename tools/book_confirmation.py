"""One local confirmation for a complete source book, outside exported editions and model memory."""

import json
from pathlib import Path

import book_pairs as bp
from mip.runtime import fingerprint, local

VERSION = "book-confirmation/1"
DEFAULT_RESTORE = "moss-v2"
BATCH_MODES = ("off", "auto", DEFAULT_RESTORE)


def identity(root, book, rows):
    # The setting belongs to this user and the whole ordered inventory, independent
    # of page selection, provider, edition, worker state, output path and browser.
    key = fingerprint([str(Path.home()), book])
    scope = fingerprint([VERSION, key, [[r["scan"]["file"], r["scan"]["sha256"]] for r in rows]])
    return local(root, Path("Local", "book-confirmations", key + ".json")), scope


def load(root, book, rows):
    path, scope = identity(root, book, rows)
    try:
        record = json.loads(path.read_bytes())
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return None
    if (
        isinstance(record, dict)
        and record.get("version") == VERSION
        and record.get("scope") == scope
        and record.get("accepted") is True
        and record.get("restore") in BATCH_MODES
    ):
        return record["restore"]
    return None


def accept(root, book, rows, mode):
    if mode not in BATCH_MODES:
        raise ValueError("Неизвестный режим восстановления книги.")
    path, scope = identity(root, book, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    bp.atomic(path, bp.serialize(dict(version=VERSION, scope=scope, accepted=True, restore=mode)))
