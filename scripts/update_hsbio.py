import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CONSTITUENTS_PATH = DATA_DIR / "hsbio_constituents_20261130.json"
FLOWS_PATH = DATA_DIR / "radar_flows.json"
FALLBACK_FLOWS_PATH = DATA_DIR / "ccass_latest.json"
OUT_PATH = DATA_DIR / "hsbio_dashboard.json"

HKT = timezone(timedelta(hours=8))


def _extract_flow_pair(entry: dict):
    f5 = None
    for k in ("flow5", "flow_5d", "flow5d", "net_flow_5d", "southbound_5d"):
        if entry.get(k) is not None:
            f5 = entry.get(k)
            break
    f20 = None
    for k in ("flow20", "flow_20d", "flow20d", "net_flow_20d", "southbound_20d"):
        if entry.get(k) is not None:
            f20 = entry.get(k)
            break
    return f5, f20


def _index_entries(raw, mapping: dict, only_fill_missing: bool = False):
    if isinstance(raw, dict):
        if isinstance(raw.get("stocks"), (dict, list)):
            raw = raw["stocks"]
        elif isinstance(raw.get("rows"), list):
            raw = raw["rows"]

    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        items = [
            (r.get("yf_ticker") or r.get("ticker") or r.get("code_5") or r.get("code_4") or r.get("code") or "", r)
            for r in raw
            if isinstance(r, dict)
        ]
    else:
        return mapping

    for key, val in items:
        if not key or not isinstance(val, dict):
            continue
        f5, f20 = _extract_flow_pair(val)
        if f5 is None and f20 is None:
            continue
        k = str(key).strip().upper()
        digits = "".join(ch for ch in k if ch.isdigit())
        aliases = [k]
        if digits:
            aliases.extend([digits.zfill(4), digits.zfill(5), f"{digits.zfill(4)}.HK"])

        for alias in aliases:
            cur = mapping.get(alias, {})
            if only_fill_missing:
                mapping[alias] = {
                    "flow5": cur.get("flow5") if cur.get("flow5") is not None else f5,
                    "flow20": cur.get("flow20") if cur.get("flow20") is not None else f20,
                }
            else:
                mapping[alias] = {"flow5": f5, "flow20": f20}
    return mapping


def load_flows_map(primary_path: Path, fallback_path: Path = FALLBACK_FLOWS_PATH) -> dict:
    mapping = {}
    if primary_path.exists():
        try:
            with open(primary_path, "r", encoding="utf-8") as f:
                _index_entries(json.load(f), mapping, only_fill_missing=False)
        except Exception as e:
            print(f"[WARN] Failed to read {primary_path.name}: {e}")
    if fallback_path.exists():
        try:
            with open(fallback_path, "r", encoding="utf-8") as f:
                _index_entries(json.load(f), mapping, only_fill_missing=True)
        except Exception as e:
            print(f"[WARN] Failed to read {fallback_path.name}: {e}")
    return mapping


def lookup_flow(flows_map: dict, item: dict):
    for cand in (
        item.get("yf_ticker", "").upper(),
        item.get("code_5", ""),
        item.get("code_4", ""),
        f"{item.get('code_4', '')}.HK",
    ):
        if cand in flows_map:
            entry = flows_map[cand]
            return entry.get("flow5"), entry.get("flow20")
    return None, None


def calc_sata(chg_5d, chg_20d, ma20_bias, vol_ratio, breakout_20d, flow5=None):
    score = 50.0
    if ma20_bias is not None:
        score += max(-15.0, min(20.0, ma20_bias * 1.2))
    if chg_20d is not None:
        score += max(-12.0, min(15.0, chg_20d * 0.6))
    if vol_ratio is not None:
        if vol_ratio >= 1.5:
            score += 10.0
        elif vol_ratio >= 1.1:
            score += 5.0
        elif vol_ratio < 0.7 and (chg_5d or 0) < 0:
            score -= 6.0
    if breakout_20d:
        score += 10.0
    if flow5 is not None:
        if flow5 > 0:
            score += 5.0
        elif flow5 < 0:
            score -= 5.0
    return round(max(0.0, min(100.0, score)), 1)


def classify_signal(above_ma20, breakout_20d, vol_ratio, chg_1d):
    if breakout_20d and (vol_ratio or 0) >= 1.3:
        return "STRONG_BREAKOUT"
    if above_ma20 and (chg_1d or 0) > 0 and (vol_ratio or 0) >= 1.0:
        return "RESONANCE_BUY"
    if above_ma20:
        return "WATCH"
    return "WEAK"


def fetch_history_map(tickers):
    series_map = {}
    for tk in tickers:
        df_tk = None
        for attempt in range(2):
            try:
                df_tk = yf.Ticker(tk).history(period="3mo", interval="1d", auto_adjust=False, timeout=20)
                if df_tk is not None and not df_tk.empty:
                    break
            except Exception as e:
                print(f"[WARN] {tk} attempt {attempt+1}: {e}")
            time.sleep(0.6)
        series_map[tk] = df_tk
        time.sleep(0.25)
    return series_map


def main():
    with open(CONSTITUENTS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    constituents = meta["constituents"]
    flows_map = load_flows_map(FLOWS_PATH, FALLBACK_FLOWS_PATH)
    tickers = [c["yf_ticker"] for c in constituents]
    series_map = fetch_history_map(tickers)

    rows = []
    for item in constituents:
        tk = item["yf_ticker"]
        flow5, flow20 = lookup_flow(flows_map, item)
        row = {
            "code_4": item["code_4"],
            "code_5": item["code_5"],
            "yf_ticker": tk,
            "name": item["name"],
            "weight_pct": item["weight_pct"],
            "close": None,
            "chg_1d": None,
            "chg_5d": None,
            "chg_20d": None,
            "ma20_bias": None,
            "vol_ratio": None,
            "above_ma20": False,
            "breakout_20d": False,
            "signal": "WEAK",
            "sata_score": 50.0,
            "flow5": flow5,
            "flow20": flow20,
        }

        try:
            df = series_map.get(tk)
            if df is not None and not df.empty and "Close" in df.columns:
                close = df["Close"].dropna()
                high = df["High"].dropna() if "High" in df.columns else close
                vol = df["Volume"].dropna() if "Volume" in df.columns else pd.Series(dtype=float)

                if len(close) >= 1:
                    row["close"] = round(float(close.iloc[-1]), 2)
                if len(close) >= 2:
                    row["chg_1d"] = round((float(close.iloc[-1]) / float(close.iloc[-2]) - 1) * 100, 2)
                if len(close) >= 6:
                    row["chg_5d"] = round((float(close.iloc[-1]) / float(close.iloc[-6]) - 1) * 100, 2)
                if len(close) >= 21:
                    row["chg_20d"] = round((float(close.iloc[-1]) / float(close.iloc[-21]) - 1) * 100, 2)
                    prev_high_20 = float(high.iloc[-21:-1].max())
                    row["breakout_20d"] = float(close.iloc[-1]) > prev_high_20
                if len(close) >= 20:
                    ma20 = float(close.tail(20).mean())
                    if ma20 > 0:
                        row["ma20_bias"] = round((float(close.iloc[-1]) / ma20 - 1) * 100, 2)
                        row["above_ma20"] = float(close.iloc[-1]) > ma20
                if len(vol) >= 20:
                    avg_vol20 = float(vol.iloc[-20:].mean())
                    if avg_vol20 > 0:
                        row["vol_ratio"] = round(float(vol.iloc[-1]) / avg_vol20, 2)

                row["signal"] = classify_signal(
                    row["above_ma20"], row["breakout_20d"], row["vol_ratio"], row["chg_1d"]
                )
                row["sata_score"] = calc_sata(
                    row["chg_5d"], row["chg_20d"], row["ma20_bias"], row["vol_ratio"], row["breakout_20d"], flow5=flow5
                )
        except Exception as e:
            print(f"[WARN] {tk}: {e}")

        rows.append(row)

    valid_rows = [r for r in rows if r["close"] is not None]
    above_ma20_cnt = sum(1 for r in valid_rows if r["above_ma20"])
    bo_cnt = sum(1 for r in valid_rows if r["breakout_20d"])
    avg_sata = round(sum(r["sata_score"] for r in valid_rows) / len(valid_rows), 1) if valid_rows else 0.0
    breadth_pct = round(above_ma20_cnt / len(valid_rows) * 100, 1) if valid_rows else 0.0

    def weighted_avg(key):
        items = [(r[key], r["weight_pct"]) for r in rows if r[key] is not None]
        w_sum = sum(w for _, w in items)
        return round(sum(v * w for v, w in items) / w_sum, 2) if w_sum > 0 else None

    output = {
        "index": meta["index"],
        "index_name": meta["index_name"],
        "as_of_constituents": meta["as_of"],
        "updated_at_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT"),
        "flows_loaded": bool(flows_map),
        "summary": {
            "total_stocks": len(rows),
            "valid_stocks": len(valid_rows),
            "above_ma20_count": above_ma20_cnt,
            "breadth_ma20_pct": breadth_pct,
            "breakout_20d_count": bo_cnt,
            "avg_sata_score": avg_sata,
            "weighted_chg_1d": weighted_avg("chg_1d"),
            "weighted_chg_5d": weighted_avg("chg_5d"),
            "weighted_chg_20d": weighted_avg("chg_20d"),
            "weighted_flow5": weighted_avg("flow5"),
            "weighted_flow20": weighted_avg("flow20"),
        },
        "rows": rows,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Saved {OUT_PATH} (flows_loaded={bool(flows_map)}, BO20={bo_cnt}, avg_SATA={avg_sata}).")


if __name__ == "__main__":
    main()
