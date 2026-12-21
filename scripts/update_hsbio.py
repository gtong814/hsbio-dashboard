import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
CONSTITUENTS_PATH = BASE_DIR / "data" / "hsbio_constituents_20261130.json"
OUT_PATH = BASE_DIR / "data" / "hsbio_dashboard.json"

HKT = timezone(timedelta(hours=8))


def main():
    with open(CONSTITUENTS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    constituents = meta["constituents"]
    tickers = [c["yf_ticker"] for c in constituents]

    print(f"Downloading {len(tickers)} tickers from yfinance...")
    raw = yf.download(
        tickers=tickers,
        period="3mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )

    rows = []
    for item in constituents:
        tk = item["yf_ticker"]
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
        }

        try:
            df = raw[tk].dropna(how="all") if len(tickers) > 1 else raw.dropna(how="all")
            if df is not None and not df.empty and "Close" in df.columns:
                close = df["Close"].dropna()
                vol = df["Volume"].dropna() if "Volume" in df.columns else pd.Series(dtype=float)

                if len(close) >= 1:
                    last_c = float(close.iloc[-1])
                    row["close"] = round(last_c, 2)
                if len(close) >= 2:
                    row["chg_1d"] = round((float(close.iloc[-1]) / float(close.iloc[-2]) - 1) * 100, 2)
                if len(close) >= 6:
                    row["chg_5d"] = round((float(close.iloc[-1]) / float(close.iloc[-6]) - 1) * 100, 2)
                if len(close) >= 21:
                    row["chg_20d"] = round((float(close.iloc[-1]) / float(close.iloc[-21]) - 1) * 100, 2)
                if len(close) >= 20:
                    ma20 = float(close.tail(20).mean())
                    if ma20 > 0:
                        row["ma20_bias"] = round((float(close.iloc[-1]) / ma20 - 1) * 100, 2)
                        row["above_ma20"] = float(close.iloc[-1]) > ma20
                if len(vol) >= 20:
                    avg_vol20 = float(vol.iloc[-20:].mean())
                    if avg_vol20 > 0:
                        row["vol_ratio"] = round(float(vol.iloc[-1]) / avg_vol20, 2)
        except Exception as e:
            print(f"[WARN] {tk}: {e}")

        rows.append(row)

    valid_rows = [r for r in rows if r["close"] is not None]
    above_ma20_cnt = sum(1 for r in valid_rows if r["above_ma20"])
    breadth_pct = round(above_ma20_cnt / len(valid_rows) * 100, 1) if valid_rows else 0.0

    # 計算權重加權的 1日 / 5日 漲跌
    def weighted_avg(key):
        items = [(r[key], r["weight_pct"]) for r in rows if r[key] is not None]
        w_sum = sum(w for _, w in items)
        return round(sum(v * w for v, w in items) / w_sum, 2) if w_sum > 0 else 0.0

    output = {
        "index": meta["index"],
        "index_name": meta["index_name"],
        "as_of_constituents": meta["as_of"],
        "updated_at_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT"),
        "summary": {
            "total_stocks": len(rows),
            "valid_stocks": len(valid_rows),
            "above_ma20_count": above_ma20_cnt,
            "breadth_ma20_pct": breadth_pct,
            "weighted_chg_1d": weighted_avg("chg_1d"),
            "weighted_chg_5d": weighted_avg("chg_5d"),
            "weighted_chg_20d": weighted_avg("chg_20d"),
        },
        "rows": rows,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Saved {OUT_PATH} ({len(valid_rows)}/{len(rows)} valid).")


if __name__ == "__main__":
    main()
