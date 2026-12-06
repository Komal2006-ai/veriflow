import functools
import hashlib
import json
import os

CACHE_FILE = os.path.join("results", "cache.json")
_cache = None


def _load():
    global _cache
    if _cache is None:
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    return _cache


def _save():
    os.makedirs("results", exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False)


def cached(name):
    """Cache a function's result on disk. Empty results (failures) are not cached."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            raw = json.dumps(
                [name, os.getenv("GEMINI_MODEL", ""), args, kwargs],
                sort_keys=True,
                default=str,
                ensure_ascii=False,
            )
            key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            cache = _load()
            if key in cache:
                return cache[key]
            result = fn(*args, **kwargs)
            if result:
                cache[key] = result
                _save()
            return result

        return wrapper

    return decorator