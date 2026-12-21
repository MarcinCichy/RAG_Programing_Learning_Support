"""Small local ledger: SDK counts only, no prompts, credentials or account queries."""
import copy
import json
import logging
import os
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import Lock

_lock = Lock()
_state = None
_path = None
_storage_ok = True


def now():
    return datetime.now(timezone.utc)


def amount(name, default=""):
    try:
        value = Decimal(os.getenv(name, default))
        return value if value.is_finite() and 0 <= value <= 1000000 else None
    except InvalidOperation:
        return None


def counts(usage):
    values = [getattr(usage, key, None) for key in
              ("prompt_tokens", "completion_tokens", "total_tokens")]
    if not all(type(v) is int and 0 <= v <= 10**12 for v in values):
        return None
    if values[0] + values[1] != values[2]:
        return None
    return dict(zip(("input", "output", "total"), values))


def limits(headers):
    result = {}
    for kind in ("requests", "tokens"):
        for field in ("limit", "remaining", "reset"):
            key = f"x-ratelimit-{field}-{kind}"
            value = headers.get(key) if headers is not None else None
            pattern = r"[0-9]{1,15}" if field != "reset" else r"(?:[0-9]{1,9}(?:\.[0-9]{1,6})?(?:ms|s|m|h|d))+"
            if isinstance(value, str) and len(value) <= 80 and re.fullmatch(pattern, value):
                result[f"{field}_{kind}"] = value
    return result


def _load():
    global _state, _path, _storage_ok
    path = Path(os.getenv("RAG_API_USAGE_FILE", "data/api_usage.json"))
    if _state is not None and path == _path:
        return
    _path, _storage_ok = path, True
    _state = {"version": 1, "days": {}, "last": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Validate by rebuilding the fixed schema; arbitrary stored strings never reach the UI.
        if data.get("version") != 1 or not isinstance(data.get("days"), dict):
            raise ValueError()
        for day, row in data["days"].items():
            datetime.strptime(day, "%Y-%m-%d")
            if not all(type(row.get(k)) is int and row[k] >= 0 for k in
                       ("requests", "input", "output", "total", "unknown_usage", "unpriced")):
                raise ValueError()
            cost = Decimal(row["cost_usd"])
            if not cost.is_finite() or cost < 0:
                raise ValueError()
            _state["days"][day] = {k: row[k] for k in
                ("requests", "input", "output", "total", "unknown_usage", "unpriced")}
            _state["days"][day]["cost_usd"] = str(cost)
        last = data.get("last")
        if last is not None:
            at = datetime.fromisoformat(last["at"])
            stored_tokens = last.get("tokens")
            if stored_tokens is not None:
                if (not all(type(stored_tokens.get(k)) is int and 0 <= stored_tokens[k] <= 10**12
                            for k in ("input", "output", "total"))
                        or stored_tokens["input"] + stored_tokens["output"] != stored_tokens["total"]):
                    raise ValueError()
                stored_tokens = {k: stored_tokens[k] for k in ("input", "output", "total")}
            stored_cost = last.get("cost_usd")
            if stored_cost is not None:
                stored_cost = Decimal(stored_cost)
                if not stored_cost.is_finite() or stored_cost < 0:
                    raise ValueError()
                stored_cost = str(stored_cost)
            stored_limits = limits({f"x-ratelimit-{key.replace('_', '-')}": value
                                    for key, value in last.get("limits", {}).items()})
            _state["last"] = dict(at=at.isoformat(), tokens=stored_tokens, cost_usd=stored_cost,
                                  limits=stored_limits, failed=last.get("failed") is True)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation, AttributeError):
        _state = {"version": 1, "days": {}, "last": None}
        _storage_ok = False


def record(usage=None, headers=None, model=None, failed=False):
    """Record once per SDK attempt, even if content validation or history saving fails."""
    global _storage_ok
    with _lock:
        _load()
        timestamp = now().isoformat()
        tokens = counts(usage)
        price_model = os.getenv("RAG_API_PRICE_MODEL", "gpt-4o-mini")
        rates = [amount("RAG_API_INPUT_USD_PER_MILLION", "0.15" if price_model == "gpt-4o-mini" else ""),
                 amount("RAG_API_OUTPUT_USD_PER_MILLION", "0.60" if price_model == "gpt-4o-mini" else "")]
        priced = (tokens is not None and all(v is not None for v in rates)
                  and model == price_model)
        cost = ((tokens["input"] * rates[0] + tokens["output"] * rates[1]) / Decimal(1000000)
                if priced else None)
        row = _state["days"].setdefault(timestamp[:10], dict(
            requests=0, input=0, output=0, total=0, unknown_usage=0, unpriced=0, cost_usd="0"))
        row["requests"] += 1
        row["unknown_usage"] += tokens is None
        row["unpriced"] += cost is None
        if tokens:
            for key, value in tokens.items():
                row[key] += value
        row["cost_usd"] = str(Decimal(row["cost_usd"]) + (cost or Decimal(0)))
        _state["last"] = dict(at=timestamp, tokens=tokens, cost_usd=str(cost) if cost is not None else None,
                              limits=limits(headers), failed=failed)
        # Never overwrite an unreadable ledger with incomplete totals.
        if _storage_ok:
            temporary = _path.with_suffix(_path.suffix + ".tmp")
            try:
                _path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(_state), encoding="utf-8")
                os.replace(temporary, _path)
            except OSError:
                _storage_ok = False
                logging.getLogger(__name__).warning("API usage persistence unavailable")


def snapshot():
    with _lock:
        _load()
        day = now().date().isoformat()
        def aggregate(prefix):
            result = dict(requests=0, input=0, output=0, total=0, unknown_usage=0, unpriced=0, cost_usd="0")
            for date, row in _state["days"].items():
                if date.startswith(prefix):
                    for key in result:
                        if key != "cost_usd":
                            result[key] += row[key]
                    result["cost_usd"] = str(Decimal(result["cost_usd"]) + Decimal(row["cost_usd"]))
            return result
        month = aggregate(day[:7])
        threshold = amount("RAG_API_MONTHLY_WARNING_USD", "1")
        return copy.deepcopy(dict(day=aggregate(day), month=month, last=_state["last"],
            timezone="UTC", storage_ok=_storage_ok,
            warning_usd=str(threshold) if threshold is not None else None,
            warning=threshold is not None and Decimal(month["cost_usd"]) >= threshold))
