"""
Stock Market Pulse — dataset preparation.

Builds the daily stock dataset used to train the direction-prediction model.
It first tries to download ~1 year of real Apple  data with yfinance;
if that is unavailable (no internet / package missing), it deterministically
generates a realistic synthetic dataset so the pipeline always runs.

Output columns (one row per trading day):
    Date, Open, High, Low, Close, Volume, MA5, MA10, Target

Target (next-day move):
    1 (UP)   -> tomorrow's Close > today's Close
    0 (DOWN) -> tomorrow's Close <= today's Close
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "stock_data.csv"
TICKER = "AAPL"
SEED = 42


def _download_real_data() -> pd.DataFrame | None:
    """Try to fetch ~1 year of real daily prices. Returns None on any failure."""
    try:
        import yfinance as yf

        df = yf.download(TICKER, period="1y", interval="1d", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        # yfinance can return multi-index columns; flatten to single level.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
        print(f"[data] Downloaded {len(df)} rows of real {TICKER} data.")
        return df
    except Exception as exc:  # if any failure, fall back to synthetic
        print(f"[data] Real download unavailable ({exc}); using synthetic data.")
        return None


def _generate_synthetic_data(n_days: int = 365) -> pd.DataFrame:
    """Deterministic geometric-random-walk price series with volume."""
    rng = np.random.default_rng(SEED)

    dates = pd.bdate_range(end="2026-06-19", periods=n_days)
    # Daily returns with slight upward drift, then turn into a price path.
    daily_returns = rng.normal(loc=0.0005, scale=0.018, size=n_days)
    close = 150 * np.exp(np.cumsum(daily_returns))

    # Build Open/High/Low around Close with small intraday noise.
    open_ = close * (1 + rng.normal(0, 0.005, n_days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n_days)))

    # Volume tends to rise on bigger absolute moves.
    base_volume = 50_000_000
    volume = base_volume * (1 + 3 * np.abs(daily_returns)) * rng.uniform(0.8, 1.2, n_days)

    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume.astype(np.int64),
        }
    )
    print(f"[data] Generated {len(df)} rows of synthetic data (seed={SEED}).")
    return df


def add_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add moving averages and the binary next-day Target, then drop NaNs."""
    df = df.sort_values("Date").reset_index(drop=True)

    # Moving averages capture short-term trend (from EDA homework).
    df["MA5"] = df["Close"].rolling(window=5).mean()
    df["MA10"] = df["Close"].rolling(window=10).mean()

    # Target: 1 if NEXT day's close is higher than today's, else 0.
    next_close = df["Close"].shift(-1)
    df["Target"] = (next_close > df["Close"]).astype("float")
    # The final row has no "next day" -> mark its target undefined so it is dropped.
    df.loc[df.index[-1], "Target"] = np.nan

    # Drop rows missing a moving average 
    df = df.dropna().reset_index(drop=True)
    df["Target"] = df["Target"].astype(int)
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = _download_real_data()
    if df is None:
        df = _generate_synthetic_data()

    df = add_features_and_target(df)
    df.to_csv(DATA_PATH, index=False)

    up = int(df["Target"].sum())
    print(f"[data] Saved {len(df)} rows -> {DATA_PATH}")
    print(f"[data] Class balance: UP={up} ({up / len(df):.1%}), DOWN={len(df) - up}")


if __name__ == "__main__":
    main()
