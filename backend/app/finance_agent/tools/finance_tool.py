"""Structured finance market tools backed by yfinance.

This module exposes a small set of parameterized tools for the finance
subagent, plus a backward-compatible natural-language wrapper
``Finance_API_Tool`` used by older routing code.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional

import yfinance as yf
from langchain_core.tools import tool


SYMBOL_REGEX = re.compile(r"(?<![A-Za-z0-9.])([A-Za-z]{1,6}(?:\.[A-Za-z]{1,3})?)(?![A-Za-z0-9.])")
DAY_WINDOW_REGEX = re.compile(r"(\d{1,3})\s*(?:天|日|d|day|days)")
WEEK_WINDOW_REGEX = re.compile(r"(\d{1,2})\s*(?:周|w|week|weeks)")
MONTH_WINDOW_REGEX = re.compile(r"(\d{1,2})\s*(?:月|mo|month|months)")
CHINESE_DAY_WINDOW_REGEX = re.compile(r"([一二两三四五六七八九十]{1,3})\s*(?:天|日)")
CHINESE_WEEK_WINDOW_REGEX = re.compile(r"([一二两三四五六七八九十]{1,3})\s*周")
CHINESE_MONTH_WINDOW_REGEX = re.compile(r"([一二两三四五六七八九十]{1,3})\s*(?:月|个月)")
DATE_REGEX = re.compile(r"(?<!\d)(20\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")

BLACKLIST = {
    "what",
    "price",
    "stock",
    "news",
    "today",
    "about",
    "and",
    "the",
    "is",
    "are",
}
SUPPORTED_WINDOWS = (7, 30)
HISTORICAL_DATA_KEYWORDS = (
    "历史价格",
    "历史数据",
    "每日数据",
    "每日收盘价",
    "daily data",
    "daily prices",
    "daily price",
    "historical data",
    "historical prices",
    "history",
    "historical",
)


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _normalize_symbol(symbol: str) -> str:
    return symbol.strip().upper()


def _extract_symbol(query: str) -> Optional[str]:
    candidates = SYMBOL_REGEX.findall(query)
    for candidate in candidates:
        token = candidate.upper()
        if token.lower() in BLACKLIST:
            continue
        if len(token) <= 1:
            continue
        return token
    return None


def _chinese_num_to_int(token: str) -> Optional[int]:
    token = token.strip()
    if not token:
        return None

    mapping = {
        "零": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }

    if token in mapping:
        return mapping[token]

    if "十" in token:
        left, right = token.split("十", 1)
        tens = 1 if left == "" else mapping.get(left)
        ones = 0 if right == "" else mapping.get(right)
        if tens is None or ones is None:
            return None
        return tens * 10 + ones

    return None


def _extract_requested_windows(query: str) -> List[int]:
    q = query.lower()
    windows: List[int] = []

    for num in DAY_WINDOW_REGEX.findall(q):
        day = int(num)
        if day > 0:
            windows.append(day)

    for num in WEEK_WINDOW_REGEX.findall(q):
        week_days = int(num) * 7
        if week_days > 0:
            windows.append(week_days)

    for num in MONTH_WINDOW_REGEX.findall(q):
        month_days = int(num) * 30
        if month_days > 0:
            windows.append(month_days)

    for raw in CHINESE_DAY_WINDOW_REGEX.findall(query):
        day = _chinese_num_to_int(raw)
        if day and day > 0:
            windows.append(day)

    for raw in CHINESE_WEEK_WINDOW_REGEX.findall(query):
        week = _chinese_num_to_int(raw)
        if week and week > 0:
            windows.append(week * 7)

    for raw in CHINESE_MONTH_WINDOW_REGEX.findall(query):
        month = _chinese_num_to_int(raw)
        if month and month > 0:
            windows.append(month * 30)

    if not windows:
        if any(token in q for token in ("一周", "最近一周", "last week", "past week")):
            windows.append(7)
        if any(token in q for token in ("一月", "一个月", "最近一个月", "last month", "past month")):
            windows.append(30)

    return sorted({window for window in windows if window in SUPPORTED_WINDOWS})


def _extract_date_range(query: str) -> tuple[Optional[str], Optional[str]]:
    matches = DATE_REGEX.findall(query)
    if len(matches) < 2:
        return None, None

    parsed_dates: List[datetime] = []
    for year, month, day in matches[:2]:
        try:
            parsed_dates.append(datetime(int(year), int(month), int(day)))
        except ValueError:
            return None, None

    start_dt, end_dt = parsed_dates
    if start_dt > end_dt:
        start_dt, end_dt = end_dt, start_dt
    return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")


def _wants_historical_series(query: str, start_date: Optional[str], end_date: Optional[str]) -> bool:
    if start_date and end_date:
        return True
    q = query.lower()
    return any(keyword in q for keyword in HISTORICAL_DATA_KEYWORDS)


def _validate_date_str(date_str: str) -> str:
    normalized = date_str.strip().replace("/", "-")
    datetime.strptime(normalized, "%Y-%m-%d")
    return normalized


def _classify_trend(percent_change: Optional[float]) -> str:
    if percent_change is None:
        return "unknown"
    if percent_change > 0.5:
        return "up"
    if percent_change < -0.5:
        return "down"
    return "sideways"


def _normalize_hist_index(hist_df):
    hist = hist_df.copy()
    hist.index = hist.index.tz_localize(None) if getattr(hist.index, "tz", None) else hist.index
    return hist


def _resolve_price_on_or_before(hist_df, target_dt: datetime) -> tuple[Optional[float], Optional[str]]:
    if hist_df is None or hist_df.empty:
        return None, None

    hist = _normalize_hist_index(hist_df)
    eligible = hist[hist.index <= target_dt]
    if eligible.empty:
        return None, None
    price = _safe_float(eligible["Close"].iloc[-1])
    ts = eligible.index[-1]
    return price, ts.strftime("%Y-%m-%d")


def _build_daily_bars(hist_df) -> List[Dict[str, Any]]:
    if hist_df is None or hist_df.empty:
        return []

    hist = _normalize_hist_index(hist_df)
    result: List[Dict[str, Any]] = []
    previous_close: Optional[float] = None
    for idx, row in hist.iterrows():
        open_price = _safe_float(row.get("Open"))
        high_price = _safe_float(row.get("High"))
        low_price = _safe_float(row.get("Low"))
        close_price = _safe_float(row.get("Close"))
        volume = _safe_int(row.get("Volume"))
        change_amount = None
        change_percent = None
        if close_price is not None and previous_close not in (None, 0):
            change_amount = close_price - previous_close
            change_percent = (change_amount / previous_close) * 100
        result.append(
            {
                "date": idx.strftime("%Y-%m-%d"),
                "open": round(open_price, 4) if open_price is not None else None,
                "high": round(high_price, 4) if high_price is not None else None,
                "low": round(low_price, 4) if low_price is not None else None,
                "close": round(close_price, 4) if close_price is not None else None,
                "volume": volume,
                "change_amount": round(change_amount, 4) if change_amount is not None else None,
                "change_percent": f"{change_percent:+.2f}%" if change_percent is not None else None,
            }
        )
        previous_close = close_price
    return result


def _error_response(symbol: Optional[str], message: str) -> Dict[str, Any]:
    return {
        "symbol": symbol,
        "as_of": _utc_now(),
        "error": message,
    }


@lru_cache(maxsize=256)
def _fetch_quote_payload(symbol: str) -> Dict[str, Any]:
    normalized_symbol = _normalize_symbol(symbol)
    ticker = yf.Ticker(normalized_symbol)
    fast_info = getattr(ticker, "fast_info", {}) or {}

    current_price = _safe_float(fast_info.get("last_price"))
    previous_close = _safe_float(fast_info.get("previous_close"))
    currency = fast_info.get("currency")

    if current_price is None or previous_close is None:
        hist = ticker.history(period="5d", interval="1d", auto_adjust=False)
        if not hist.empty:
            last_close = _safe_float(hist["Close"].iloc[-1])
            prev_close = _safe_float(hist["Close"].iloc[-2]) if len(hist) >= 2 else None
            if current_price is None:
                current_price = last_close
            if previous_close is None:
                previous_close = prev_close

    change_value = None
    percent_change = None
    if current_price is not None and previous_close not in (None, 0):
        change_value = current_price - previous_close
        percent_change = (change_value / previous_close) * 100

    return {
        "symbol": normalized_symbol,
        "price": round(current_price, 4) if current_price is not None else None,
        "change": round(change_value, 4) if change_value is not None else None,
        "percent_change": round(percent_change, 4) if percent_change is not None else None,
        "currency": currency,
        "as_of": _utc_now(),
    }


@lru_cache(maxsize=256)
def _fetch_period_change_payload(symbol: str, window_days: int) -> Dict[str, Any]:
    if window_days not in SUPPORTED_WINDOWS:
        return _error_response(symbol, f"仅支持窗口: {SUPPORTED_WINDOWS}")

    normalized_symbol = _normalize_symbol(symbol)
    ticker = yf.Ticker(normalized_symbol)
    hist_period = f"{max(45, window_days + 14)}d"
    hist = ticker.history(period=hist_period, interval="1d", auto_adjust=False)
    if hist.empty:
        return _error_response(normalized_symbol, "未获取到历史行情数据")

    hist = _normalize_hist_index(hist)
    end_dt = hist.index[-1].to_pydatetime()
    end_close = _safe_float(hist["Close"].iloc[-1])
    start_close, start_date = _resolve_price_on_or_before(hist, end_dt - timedelta(days=window_days))
    end_date = end_dt.strftime("%Y-%m-%d")

    change_value = None
    percent_change = None
    if end_close is not None and start_close not in (None, 0):
        change_value = end_close - start_close
        percent_change = (change_value / start_close) * 100

    return {
        "symbol": normalized_symbol,
        "window_days": window_days,
        "start_date": start_date,
        "end_date": end_date,
        "start_close": round(start_close, 4) if start_close is not None else None,
        "end_close": round(end_close, 4) if end_close is not None else None,
        "change": round(change_value, 4) if change_value is not None else None,
        "percent_change": round(percent_change, 4) if percent_change is not None else None,
        "trend": _classify_trend(percent_change),
        "as_of": _utc_now(),
    }


@lru_cache(maxsize=512)
def _fetch_daily_price_payload(symbol: str, date: str) -> Dict[str, Any]:
    normalized_symbol = _normalize_symbol(symbol)
    normalized_date = _validate_date_str(date)
    ticker = yf.Ticker(normalized_symbol)

    target_dt = datetime.strptime(normalized_date, "%Y-%m-%d")
    hist = ticker.history(
        start=(target_dt - timedelta(days=7)).strftime("%Y-%m-%d"),
        end=(target_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
    )
    if hist.empty:
        return _error_response(normalized_symbol, "未获取到指定日期附近的行情数据")

    close_price, resolved_date = _resolve_price_on_or_before(hist, target_dt)
    hist = _normalize_hist_index(hist)
    eligible = hist[hist.index <= target_dt]
    if eligible.empty:
        return _error_response(normalized_symbol, "指定日期之前无可用交易日数据")

    row = eligible.iloc[-1]
    return {
        "symbol": normalized_symbol,
        "requested_date": normalized_date,
        "resolved_date": resolved_date,
        "open": round(_safe_float(row.get("Open")), 4) if _safe_float(row.get("Open")) is not None else None,
        "high": round(_safe_float(row.get("High")), 4) if _safe_float(row.get("High")) is not None else None,
        "low": round(_safe_float(row.get("Low")), 4) if _safe_float(row.get("Low")) is not None else None,
        "close": round(close_price, 4) if close_price is not None else None,
        "volume": _safe_int(row.get("Volume")),
        "as_of": _utc_now(),
    }


@lru_cache(maxsize=512)
def _fetch_daily_bars_payload(symbol: str, start_date: str, end_date: str) -> Dict[str, Any]:
    normalized_symbol = _normalize_symbol(symbol)
    normalized_start = _validate_date_str(start_date)
    normalized_end = _validate_date_str(end_date)
    start_dt = datetime.strptime(normalized_start, "%Y-%m-%d")
    end_dt = datetime.strptime(normalized_end, "%Y-%m-%d")
    if start_dt > end_dt:
        start_dt, end_dt = end_dt, start_dt
        normalized_start = start_dt.strftime("%Y-%m-%d")
        normalized_end = end_dt.strftime("%Y-%m-%d")

    ticker = yf.Ticker(normalized_symbol)
    hist = ticker.history(
        start=normalized_start,
        end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=False,
    )
    if hist.empty:
        return _error_response(normalized_symbol, "未获取到指定区间的历史行情数据")

    daily_bars = _build_daily_bars(hist)
    first_close = daily_bars[0]["close"] if daily_bars else None
    last_close = daily_bars[-1]["close"] if daily_bars else None
    change_value = None
    percent_change = None
    if last_close is not None and first_close not in (None, 0):
        change_value = last_close - first_close
        percent_change = (change_value / first_close) * 100

    return {
        "symbol": normalized_symbol,
        "start_date": normalized_start,
        "end_date": normalized_end,
        "daily_bars": daily_bars,
        "change": round(change_value, 4) if change_value is not None else None,
        "percent_change": round(percent_change, 4) if percent_change is not None else None,
        "trend": _classify_trend(percent_change),
        "as_of": _utc_now(),
    }


@tool("Finance_Get_Quote", return_direct=False)
def finance_get_quote(symbol: str) -> Dict[str, Any]:
    """Get the latest quote for a stock symbol."""

    try:
        return _fetch_quote_payload(symbol)
    except Exception as exc:  # pragma: no cover
        return _error_response(_normalize_symbol(symbol), f"yfinance 查询失败: {exc}")


@tool("Finance_Get_Period_Change", return_direct=False)
def finance_get_period_change(symbol: str, window_days: int) -> Dict[str, Any]:
    """Get change and trend for a supported short window. Supported windows: 7, 30."""

    try:
        return _fetch_period_change_payload(symbol, window_days)
    except Exception as exc:  # pragma: no cover
        return _error_response(_normalize_symbol(symbol), f"yfinance 查询失败: {exc}")


@tool("Finance_Get_Daily_Price", return_direct=False)
def finance_get_daily_price(symbol: str, date: str) -> Dict[str, Any]:
    """Get OHLCV for a given date, falling back to the nearest prior trading day."""

    try:
        return _fetch_daily_price_payload(symbol, date)
    except Exception as exc:  # pragma: no cover
        return _error_response(_normalize_symbol(symbol), f"yfinance 查询失败: {exc}")


@tool("Finance_Get_Daily_Bars", return_direct=False)
def finance_get_daily_bars(symbol: str, start_date: str, end_date: str) -> Dict[str, Any]:
    """Get daily OHLCV bars for a date range."""

    try:
        return _fetch_daily_bars_payload(symbol, start_date, end_date)
    except Exception as exc:  # pragma: no cover
        return _error_response(_normalize_symbol(symbol), f"yfinance 查询失败: {exc}")


@tool("Finance_API_Tool", return_direct=False)
def finance_api_tool(query: str) -> Dict[str, Any]:
    """Backward-compatible natural-language finance tool.

    Prefer the structured finance tools for new subagent prompts.
    """

    symbol = _extract_symbol(query)
    if not symbol:
        return _error_response(None, "未在问题中识别到有效股票代码（例如 AAPL、BABA、0700.HK）。")

    start_date, end_date = _extract_date_range(query)
    requested_windows = _extract_requested_windows(query)

    try:
        if _wants_historical_series(query, start_date, end_date) and start_date and end_date:
            payload = _fetch_daily_bars_payload(symbol, start_date, end_date)
            payload["requested_date_range"] = {"start_date": payload["start_date"], "end_date": payload["end_date"]}
            payload["historical_prices"] = payload.pop("daily_bars", [])
            if payload.get("historical_prices"):
                payload["period_changes"] = [
                    {
                        "window_days": (
                            datetime.strptime(payload["end_date"], "%Y-%m-%d")
                            - datetime.strptime(payload["start_date"], "%Y-%m-%d")
                        ).days,
                        "start_date": payload["historical_prices"][0]["date"],
                        "end_date": payload["historical_prices"][-1]["date"],
                        "start_close": payload["historical_prices"][0]["close"],
                        "end_close": payload["historical_prices"][-1]["close"],
                        "change": payload.get("change"),
                        "percent_change": payload.get("percent_change"),
                        "trend": payload.get("trend"),
                    }
                ]
            quote_payload = _fetch_quote_payload(symbol)
            payload["price"] = quote_payload.get("price")
            payload["currency"] = quote_payload.get("currency")
            return payload

        if requested_windows:
            quote_payload = _fetch_quote_payload(symbol)
            quote_payload["requested_windows"] = requested_windows
            quote_payload["period_changes"] = [
                _fetch_period_change_payload(symbol, window_days) for window_days in requested_windows
            ]
            return quote_payload

        return _fetch_quote_payload(symbol)
    except Exception as exc:  # pragma: no cover
        return _error_response(symbol, f"yfinance 查询失败: {exc}")
