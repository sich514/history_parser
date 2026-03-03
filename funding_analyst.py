from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any

import ccxt
from dotenv import load_dotenv
from openai import OpenAI
import os


@dataclass
class FundingPoint:
    timestamp: int
    rate: float


@dataclass
class SymbolFundingStats:
    exchange: str
    symbol: str
    current_rate: float | None
    interval_hours: float
    history_points: int
    avg_rate_per_interval: float | None
    avg_rate_daily: float | None
    median_rate_per_interval: float | None


@dataclass
class Opportunity:
    symbol: str
    long_exchange: str
    short_exchange: str
    long_daily_rate: float
    short_daily_rate: float
    gross_daily_spread: float
    estimated_roundtrip_fee_bps: float
    net_daily_edge: float


EXCHANGE_CONFIGS: list[dict[str, Any]] = [
    {"name": "binance", "ccxt_id": "binanceusdm", "taker_fee_bps": 4.0},
    {"name": "bybit", "ccxt_id": "bybit", "taker_fee_bps": 5.5},
    {"name": "gate", "ccxt_id": "gateio", "taker_fee_bps": 5.0},
    {"name": "bitget", "ccxt_id": "bitget", "taker_fee_bps": 6.0},
]


def infer_interval_hours(points: list[FundingPoint], default_hours: float = 8.0) -> float:
    if len(points) < 2:
        return default_hours

    deltas = sorted(
        [
            (points[i].timestamp - points[i - 1].timestamp) / 3_600_000.0
            for i in range(1, len(points))
            if points[i].timestamp > points[i - 1].timestamp
        ]
    )
    if not deltas:
        return default_hours
    return max(1.0, statistics.median(deltas))


def normalize_rate_to_daily(rate_per_interval: float, interval_hours: float) -> float:
    return rate_per_interval * (24.0 / interval_hours)


def fetch_exchange_symbol_stats(
    exchange_name: str,
    ccxt_id: str,
    symbols: list[str],
    since_ms: int,
) -> list[SymbolFundingStats]:
    result: list[SymbolFundingStats] = []
    exchange_class = getattr(ccxt, ccxt_id)
    exchange = exchange_class({"enableRateLimit": True})

    try:
        markets = exchange.load_markets()
        available_symbols = set(markets.keys())

        for symbol in symbols:
            if symbol not in available_symbols:
                continue

            try:
                history_raw = exchange.fetch_funding_rate_history(symbol, since=since_ms, limit=200)
            except Exception:
                history_raw = []

            history_points = [
                FundingPoint(timestamp=int(x["timestamp"]), rate=float(x["fundingRate"]))
                for x in history_raw
                if x.get("timestamp") and x.get("fundingRate") is not None
            ]
            history_points.sort(key=lambda x: x.timestamp)

            interval_hours = infer_interval_hours(history_points)

            current_rate = None
            try:
                current = exchange.fetch_funding_rate(symbol)
                if current.get("fundingRate") is not None:
                    current_rate = float(current["fundingRate"])
            except Exception:
                pass

            if history_points:
                avg_rate = statistics.mean([p.rate for p in history_points])
                median_rate = statistics.median([p.rate for p in history_points])
                avg_daily = normalize_rate_to_daily(avg_rate, interval_hours)
            else:
                avg_rate = None
                median_rate = None
                avg_daily = normalize_rate_to_daily(current_rate, interval_hours) if current_rate is not None else None

            result.append(
                SymbolFundingStats(
                    exchange=exchange_name,
                    symbol=symbol,
                    current_rate=current_rate,
                    interval_hours=interval_hours,
                    history_points=len(history_points),
                    avg_rate_per_interval=avg_rate,
                    avg_rate_daily=avg_daily,
                    median_rate_per_interval=median_rate,
                )
            )
    finally:
        exchange.close()

    return result


def estimate_opportunities(
    stats: list[SymbolFundingStats],
    taker_fee_bps: dict[str, float],
    min_abs_spread: float,
) -> list[Opportunity]:
    by_symbol: dict[str, list[SymbolFundingStats]] = {}
    for s in stats:
        if s.avg_rate_daily is None or math.isnan(s.avg_rate_daily):
            continue
        by_symbol.setdefault(s.symbol, []).append(s)

    ops: list[Opportunity] = []
    for symbol, entries in by_symbol.items():
        if len(entries) < 2:
            continue

        sorted_entries = sorted(entries, key=lambda x: x.avg_rate_daily)
        low = sorted_entries[0]
        high = sorted_entries[-1]
        spread = high.avg_rate_daily - low.avg_rate_daily
        if spread < min_abs_spread:
            continue

        fee_bps = taker_fee_bps.get(low.exchange, 8.0) + taker_fee_bps.get(high.exchange, 8.0)
        fee_rate = fee_bps / 10_000.0
        net_edge = spread - fee_rate

        ops.append(
            Opportunity(
                symbol=symbol,
                long_exchange=low.exchange,
                short_exchange=high.exchange,
                long_daily_rate=low.avg_rate_daily,
                short_daily_rate=high.avg_rate_daily,
                gross_daily_spread=spread,
                estimated_roundtrip_fee_bps=fee_bps,
                net_daily_edge=net_edge,
            )
        )

    ops.sort(key=lambda x: x.net_daily_edge, reverse=True)
    return ops


def generate_ai_report(opps: list[Opportunity], stats: list[SymbolFundingStats], top_n: int = 5) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()

    if not api_key:
        return "OPENAI_API_KEY не задан. Показываю только количественный скрининг без LLM-комментария."

    client = OpenAI(api_key=api_key)

    payload = {
        "opportunities": [asdict(x) for x in opps[:top_n]],
        "stats": [asdict(s) for s in stats],
        "task": (
            "Ты — риск-аналитик крипто деривативов. Оцени дельта-нейтральные funding arbitrage идеи. "
            "Сфокусируйся на устойчивости спреда, рисках (ликвидность, basis, ADL, биржевые риски), "
            "предложи 1-3 лучшие сделки и условия входа/выхода. Формат: кратко, списком."
        ),
    }

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(payload, ensure_ascii=False)}],
            }
        ],
    )
    return response.output_text.strip()


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Funding arbitrage analyst (delta-neutral)")
    parser.add_argument("--days", type=int, default=14, help="History depth in days")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
        help="Perp symbols to scan",
    )
    parser.add_argument(
        "--min-spread",
        type=float,
        default=0.0002,
        help="Minimum gross daily spread (rate) to consider",
    )

    args = parser.parse_args()

    since_ms = int((time.time() - args.days * 24 * 3600) * 1000)

    all_stats: list[SymbolFundingStats] = []
    fee_map = {}

    for cfg in EXCHANGE_CONFIGS:
        fee_map[cfg["name"]] = float(cfg["taker_fee_bps"])
        try:
            chunk = fetch_exchange_symbol_stats(
                exchange_name=cfg["name"],
                ccxt_id=cfg["ccxt_id"],
                symbols=args.symbols,
                since_ms=since_ms,
            )
            all_stats.extend(chunk)
            print(f"[ok] {cfg['name']}: {len(chunk)} symbol stats")
        except Exception as exc:
            print(f"[warn] {cfg['name']} failed: {exc}")

    if not all_stats:
        print("No funding data collected.")
        return

    opportunities = estimate_opportunities(
        stats=all_stats,
        taker_fee_bps=fee_map,
        min_abs_spread=args.min_spread,
    )

    print("\n=== Quant screening ===")
    for i, op in enumerate(opportunities[:10], start=1):
        print(
            f"{i:02d}. {op.symbol}: LONG {op.long_exchange} / SHORT {op.short_exchange} | "
            f"gross={op.gross_daily_spread:.5%} | net={op.net_daily_edge:.5%} | fees={op.estimated_roundtrip_fee_bps:.1f}bps"
        )

    print("\n=== AI analyst view ===")
    try:
        report = generate_ai_report(opportunities, all_stats, top_n=5)
        print(report)
    except Exception as exc:
        print(f"AI analysis failed: {exc}")


if __name__ == "__main__":
    main()
