import os
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf
from supabase import Client, create_client

VN_TZ = timezone(timedelta(hours=7))
LITERS_PER_GALLON = 3.785411784

PASS_THROUGH_FACTORS = {
    "E5RON92": 1.15,
    "RON95-III": 1.24,
    "DO 0.05S": 1.10,
}


def get_supabase_client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_KEY"]
    return create_client(url, key)


def get_usd_vnd_rate() -> float:
    vcb_url = "https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx?b=10"
    try:
        resp = requests.get(vcb_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for exrate in root.findall(".//Exrate"):
            if exrate.attrib.get("CurrencyCode") == "USD":
                return float(exrate.attrib.get("Sell", "").replace(",", ""))
    except Exception as e:
        print(f"[Cảnh báo] Lỗi VCB XML ({e}), chuyển sang Yahoo Finance...")

    fx_hist = yf.Ticker("VND=X").history(period="5d")
    return float(fx_hist["Close"].dropna().iloc[-1])


def fetch_market_history(days: int = 30) -> pd.DataFrame:
    tickers = {"rbob": "RB=F", "ho": "HO=F", "brent": "BZ=F"}
    frames = {}
    for col, symbol in tickers.items():
        hist = yf.Ticker(symbol).history(period=f"{days}d")
        if hist.empty:
            raise RuntimeError(f"Không tải được dữ liệu cho {symbol}")
        s = hist["Close"].copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        frames[col] = s
    return pd.DataFrame(frames).ffill().dropna()


def get_cycle_dates(now_vn: datetime) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Trả về (Thứ Năm gần nhất, Thứ Năm kỳ tới)."""
    days_ahead = (3 - now_vn.weekday()) % 7
    if days_ahead == 0 and now_vn.hour >= 15:
        days_ahead = 7
    next_thu = pd.Timestamp((now_vn + timedelta(days=days_ahead)).date())
    last_thu = next_thu - timedelta(days=7)
    return last_thu, next_thu


def get_latest_retail_prices(sb: Client) -> dict[str, int]:
    res = (
        sb.table("retail_prices")
        .select("effective_date, product, price_zone1")
        .order("effective_date", desc=True)
        .limit(10)
        .execute()
    )
    if not res.data:
        raise RuntimeError("Bảng retail_prices chưa có dữ liệu giá hiện tại.")

    latest_date = res.data[0]["effective_date"]
    return {
        row["product"]: int(row["price_zone1"])
        for row in res.data
        if row["effective_date"] == latest_date
    }


def make_advice(change_vnd: int) -> str:
    if change_vnd >= 200:
        return "Nên đổ đầy bình trước 15h Thứ Năm (dự báo tăng rõ)."
    if change_vnd <= -200:
        return "Nên chờ sau 15h Thứ Năm mới đổ (dự báo giảm)."
    return "Biến động nhẹ — Có thể đổ bình thường theo nhu cầu."


def run_pipeline():
    now_vn = datetime.now(VN_TZ)
    sb = get_supabase_client()

    usd_vnd = get_usd_vnd_rate()
    df = fetch_market_history(days=30)
    current_prices = get_latest_retail_prices(sb)

    market_rows = []
    for dt, row in df.tail(7).iterrows():
        market_rows.append({
            "trade_date": dt.strftime("%Y-%m-%d"),
            "rbob_usd_gal": round(float(row["rbob"]), 4),
            "ho_usd_gal": round(float(row["ho"]), 4),
            "brent_usd_bbl": round(float(row["brent"]), 2),
            "usd_vnd": round(usd_vnd, 2),
            "updated_at": now_vn.isoformat(),
        })
    sb.table("market_data").upsert(market_rows, on_conflict="trade_date").execute()
    print(f"[OK] Đã đồng bộ {len(market_rows)} phiên vào bảng market_data.")

    last_thu, next_thu = get_cycle_dates(now_vn)
    prev_thu = last_thu - timedelta(days=7)

    prev_cycle = df[(df.index >= prev_thu) & (df.index <= last_thu)]
    curr_cycle = df[df.index > last_thu]
    if curr_cycle.empty or prev_cycle.empty:
        curr_cycle = df.tail(1)
        prev_cycle = df.iloc[-6:-1]

    delta_rbob_vnd = (
        (curr_cycle["rbob"].mean() - prev_cycle["rbob"].mean()) / LITERS_PER_GALLON
    ) * usd_vnd
    delta_ho_vnd = (
        (curr_cycle["ho"].mean() - prev_cycle["ho"].mean()) / LITERS_PER_GALLON
    ) * usd_vnd

    forecast_rows = []
    for product, curr_price in current_prices.items():
        if product not in PASS_THROUGH_FACTORS:
            continue
        base_delta = delta_ho_vnd if "DO" in product else delta_rbob_vnd
        est_change = int(round((base_delta * PASS_THROUGH_FACTORS[product]) / 10) * 10)
        forecast_rows.append({
            "target_date": next_thu.strftime("%Y-%m-%d"),
            "product": product,
            "current_price": curr_price,
            "predicted_change": est_change,
            "predicted_price": curr_price + est_change,
            "bog_low_change": est_change - 200,
            "bog_high_change": est_change + 200,
            "advice": make_advice(est_change),
            "updated_at": now_vn.isoformat(),
        })

    sb.table("forecasts").upsert(forecast_rows, on_conflict="target_date,product").execute()
    print(f"[OK] Đã cập nhật dự báo kỳ {next_thu.strftime('%d/%m/%Y')} cho {len(forecast_rows)} mặt hàng.")


if __name__ == "__main__":
    run_pipeline()
