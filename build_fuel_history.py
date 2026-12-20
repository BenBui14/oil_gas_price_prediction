import os
import re
import time
import warnings
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

RAW_PETROLIMEX_CSV = "petrolimex_raw.csv"
OUTPUT_CSV = "fuel_history.csv"

PETROLIMEX_LIST_URLS = [
    "https://www.petrolimex.com.vn",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}


def parse_mixed_date(val) -> pd.Timestamp:
    s = str(val).strip()
    if "/" in s:
        return pd.to_datetime(s, dayfirst=True).normalize()
    return pd.to_datetime(s).normalize()


def parse_vnd_price(raw_num: str) -> int:
    return int(re.sub(r"[^\d]", "", raw_num))


def extract_announcement_from_html(html: str) -> tuple[pd.Timestamp | None, int | None]:
    if not HAS_BS4:
        return None, None

    soup = BeautifulSoup(html, "html.parser")
    text = " ".join(soup.get_text(" ", strip=True).split())

    date_match = re.search(
        r"(?:từ\s+15\s*giờ|áp\s*dụng\s*từ|từ\s+ngày)[^.\d]{0,30}(\d{1,2}[\/\-]\d{1,2}[\/\-]20\d{2})",
        text,
        flags=re.IGNORECASE,
    )
    if not date_match:
        date_match = re.search(r"(\d{1,2}[\/\-]\d{1,2}[\/\-]20\d{2})", text)

    price_match = re.search(
        r"RON\s*95[\s\-–]*III.{0,120}?(\d{2}[.,]\d{3})",
        text,
        flags=re.IGNORECASE,
    )

    if not date_match or not price_match:
        return None, None

    dt = pd.to_datetime(date_match.group(1).replace("-", "/"), dayfirst=True).normalize()
    price = parse_vnd_price(price_match.group(1))
    if not (10_000 <= price <= 50_000):
        return None, None

    return dt, price


def try_scrape_petrolimex(list_urls: list[str], max_articles: int = 120) -> pd.DataFrame:
    if not HAS_BS4:
        print("[Cảnh báo] Chưa cài beautifulsoup4 — bỏ qua bước tự quét HTML.")
        return pd.DataFrame()

    article_urls = set()
    for list_url in list_urls:
        try:
            r = requests.get(list_url, headers=HEADERS, timeout=12)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                title = a.get_text(" ", strip=True).lower()
                if "điều chỉnh giá xăng" in title or "gia xang dau" in title:
                    article_urls.add(urljoin(list_url, a["href"]))
        except Exception as e:
            print(f"[Cảnh báo] Không truy cập được {list_url}: {e}")

    if not article_urls:
        return pd.DataFrame()

    rows = []
    for url in list(article_urls)[:max_articles]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            r.raise_for_status()
            dt, price = extract_announcement_from_html(r.text)
            if dt is not None and price is not None:
                rows.append({"date": dt, "price_ron95": price})
            time.sleep(0.4)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )


def load_or_create_petrolimex_raw(path: str = RAW_PETROLIMEX_CSV) -> pd.DataFrame | None:
    if os.path.exists(path):
        print(f"[1/3] Đang đọc lịch sử giá trong nước từ '{path}'...")
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = [c.strip().lower() for c in df.columns]

        if "date" not in df.columns:
            raise ValueError(f"File '{path}' cần có cột 'date'.")

        df["date"] = df["date"].apply(parse_mixed_date)
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

        if "actual_change_vnd" in df.columns:
            df["actual_change_vnd"] = pd.to_numeric(df["actual_change_vnd"], errors="coerce")
        elif "price_ron95" in df.columns or "price_zone1" in df.columns:
            price_col = "price_ron95" if "price_ron95" in df.columns else "price_zone1"
            df["price_ron95"] = df[price_col].astype(str).apply(
                lambda x: parse_vnd_price(x) if re.search(r"\d", x) else np.nan
            )
            df["actual_change_vnd"] = df["price_ron95"].diff()
        else:
            raise ValueError(
                f"File '{path}' cần có cột 'price_ron95' (hoặc 'price_zone1') "
                "hay cột 'actual_change_vnd'."
            )
        return df[["date", "actual_change_vnd"]].dropna().reset_index(drop=True)

    print(f"[1/3] Chưa thấy '{path}', đang thử quét tự động từ Petrolimex...")
    scraped = try_scrape_petrolimex(PETROLIMEX_LIST_URLS)
    if len(scraped) >= 5:
        scraped.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"      -> Đã lưu {len(scraped)} kỳ vào '{path}'. Nhớ kiểm tra lại giá Vùng 1!")
        scraped["actual_change_vnd"] = scraped["price_ron95"].diff()
        return scraped[["date", "actual_change_vnd"]].dropna().reset_index(drop=True)

    template_path = "petrolimex_raw_template.csv"
    template = pd.DataFrame({
        "date": ["2024-01-04", "2024-01-11", "2024-01-18"],
        "price_ron95": [21910, 21930, 22480],
    })
    template.to_csv(template_path, index=False, encoding="utf-8-sig")
    print(f"      -> Quét tự động lấy được ít dữ liệu ({len(scraped)} kỳ).")
    print(f"      -> Đã tạo '{template_path}'. Điền lịch sử thật, đổi tên thành '{path}' rồi chạy lại!")
    return None


def fetch_yahoo_market(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    start_str = (start_date - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    end_str = (end_date + pd.Timedelta(days=5)).strftime("%Y-%m-%d")

    tickers = {"rbob": "RB=F", "brent": "BZ=F", "fx": "VND=X"}
    series_map = {}

    for col, sym in tickers.items():
        hist = yf.Ticker(sym).history(start=start_str, end=end_str, auto_adjust=False)
        if hist.empty:
            raise RuntimeError(f"Không tải được dữ liệu Yahoo Finance cho mã '{sym}'.")
        s = hist["Close"].copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s = s[~s.index.duplicated(keep="last")]
        series_map[col] = s

    market = pd.concat(series_map, axis=1).sort_index()
    market["fx"] = market["fx"].ffill().bfill()
    market["brent"] = market["brent"].ffill()
    return market.dropna(subset=["rbob", "brent", "fx"])


def merge_with_market(raw_df: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    rows = []
    skipped = 0

    for i in range(2, len(raw_df)):
        d_prev2 = raw_df.loc[i - 2, "date"]
        d_prev = raw_df.loc[i - 1, "date"]
        d_curr = raw_df.loc[i, "date"]
        actual_chg = float(raw_df.loc[i, "actual_change_vnd"])

        # Cutoff < d_curr để không rò rỉ dữ liệu sau giờ công bố 15h VN
        curr_win = market[(market.index >= d_prev) & (market.index < d_curr)]
        prev_win = market[(market.index >= d_prev2) & (market.index < d_prev)]

        if curr_win.empty or prev_win.empty:
            skipped += 1
            continue

        rbob_curr = float(curr_win["rbob"].mean())
        rbob_prev = float(prev_win["rbob"].mean())
        brent_curr = float(curr_win["brent"].mean())
        brent_prev = float(prev_win["brent"].mean())
        fx_curr = float(curr_win["fx"].mean())
        fx_prev = float(prev_win["fx"].mean())

        if min(rbob_curr, rbob_prev, brent_curr, brent_prev, fx_curr, fx_prev) <= 0:
            skipped += 1
            continue

        rbob_late_momentum = (
            float(curr_win["rbob"].tail(2).mean() - rbob_curr)
            if len(curr_win) >= 2
            else 0.0
        )
        rbob_vol_7d = float(curr_win["rbob"].std(ddof=1)) if len(curr_win) >= 2 else 0.0
        crack_spread_usd = float(rbob_curr * 42.0 - brent_curr)

        rows.append({
            "date": d_curr.strftime("%Y-%m-%d"),
            "actual_change_vnd": int(round(actual_chg)),
            "rbob_curr": round(rbob_curr, 5),
            "rbob_prev": round(rbob_prev, 5),
            "brent_curr": round(brent_curr, 3),
            "brent_prev": round(brent_prev, 3),
            "fx_curr": round(fx_curr, 2),
            "fx_prev": round(fx_prev, 2),
            "rbob_late_momentum": round(rbob_late_momentum, 5),
            "rbob_vol_7d": round(rbob_vol_7d, 5),
            "crack_spread_usd": round(crack_spread_usd, 3),
        })

    if skipped:
        print(f"[Lưu ý] Bỏ qua {skipped} kỳ vì thiếu phiên giao dịch trong cửa sổ.")
    return pd.DataFrame(rows)


def main():
    raw_df = load_or_create_petrolimex_raw(RAW_PETROLIMEX_CSV)
    if raw_df is None or len(raw_df) < 3:
        print("[Dừng] Cần tối thiểu 3 kỳ điều chỉnh giá thật để ghép chu kỳ đầu tiên.")
        return

    print(f"[2/3] Đang tải dữ liệu Yahoo Finance ({raw_df['date'].min().date()} -> {raw_df['date'].max().date()})...")
    market = fetch_yahoo_market(raw_df["date"].min(), raw_df["date"].max())
    print(f"      -> Tải xong {len(market)} phiên giao dịch thật.")

    print("[3/3] Đang ghép dữ liệu và tạo đặc trưng...")
    out_df = merge_with_market(raw_df, market)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n[OK] Đã xuất {len(out_df)} kỳ chuẩn sang '{OUTPUT_CSV}'.")
    print(out_df.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
