import xml.etree.ElementTree as ET
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Dự báo giá xăng dầu", page_icon="⛽", layout="centered")

LITERS_PER_GALLON = 3.785411784

# Giá bán lẻ tham khảo (VNĐ/lít) — cập nhật theo kỳ công bố mới nhất
GIA_MAC_DINH = {
    "Xăng E5RON92": 19850,
    "Xăng RON95-III": 20600,
    "Dầu DO 0.05S": 18900,
}

# Hệ số truyền dẫn ước tính (gồm VAT, thuế TTĐB, thuế NK & tỷ trọng nguồn)
HE_SO = {
    "Xăng E5RON92": 1.15,
    "Xăng RON95-III": 1.24,
    "Dầu DO 0.05S": 1.10,
}


@st.cache_data(ttl=3600)
def lay_du_lieu_thi_truong():
    """Tải giá năng lượng thế giới (30 ngày) và tỷ giá USD/VND."""
    xang_tg = yf.Ticker("RB=F").history(period="30d")["Close"].squeeze().dropna()
    dau_tg = yf.Ticker("HO=F").history(period="30d")["Close"].squeeze().dropna()
    brent = yf.Ticker("BZ=F").history(period="30d")["Close"].squeeze().dropna()

    ty_gia = 25400.0
    nguon_fx = "Dự phòng mặc định"
    try:
        res = requests.get(
            "https://portal.vietcombank.com.vn/Usercontrols/TVPortal.TyGia/pXML.aspx?b=10",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        res.raise_for_status()
        root = ET.fromstring(res.content)
        for item in root.findall(".//Exrate"):
            if item.attrib.get("CurrencyCode") == "USD":
                ty_gia = float(item.attrib["Sell"].replace(",", ""))
                nguon_fx = "Vietcombank XML"
                break
    except Exception:
        try:
            fx_hist = yf.Ticker("VND=X").history(period="5d")["Close"].squeeze().dropna()
            if not fx_hist.empty:
                ty_gia = float(fx_hist.iloc[-1])
                nguon_fx = "Yahoo Finance (VND=X)"
        except Exception:
            pass

    return xang_tg, dau_tg, brent, ty_gia, nguon_fx


# --- THANH BÊN: CHO PHÉP SỬA GIÁ HIỆN TẠI TRỰC TIẾP ---
st.sidebar.header("⚙️ Giá bán lẻ hiện tại (Vùng 1)")
gia_hien_tai = {}
for ten, gia_def in GIA_MAC_DINH.items():
    gia_hien_tai[ten] = st.sidebar.number_input(
        f"{ten} (đ/lít)", min_value=10000, max_value=50000, value=gia_def, step=10
    )
st.sidebar.caption("Sửa theo thông cáo mới nhất của Petrolimex / Bộ Công Thương.")

# --- GIAO DIỆN CHÍNH ---
st.title("⛽ Dự báo giá xăng dầu kỳ tới")
st.caption("Tự động cập nhật mỗi giờ từ hợp đồng tương lai năng lượng thế giới & tỷ giá USD/VND")

with st.spinner("Đang tải dữ liệu thị trường..."):
    try:
        xang_tg, dau_tg, brent, ty_gia, nguon_fx = lay_du_lieu_thi_truong()
    except Exception as e:
        st.error(f"Không tải được dữ liệu thị trường lúc này: {e}")
        st.stop()

if len(xang_tg) < 10 or len(dau_tg) < 10:
    st.warning("Chưa đủ phiên giao dịch từ Yahoo Finance để tính chu kỳ 5 phiên.")
    st.stop()

# So sánh trung bình 5 phiên gần nhất với 5 phiên trước đó (USD/gallon -> VNĐ/lít)
lech_xang_vnd = ((xang_tg.tail(5).mean() - xang_tg.iloc[-10:-5].mean()) / LITERS_PER_GALLON) * ty_gia
lech_dau_vnd = ((dau_tg.tail(5).mean() - dau_tg.iloc[-10:-5].mean()) / LITERS_PER_GALLON) * ty_gia

ket_qua = {}
for ten, gia_cu in gia_hien_tai.items():
    chenh_lech = lech_dau_vnd if "Dầu" in ten else lech_xang_vnd
    tang_giam = int(round((chenh_lech * HE_SO[ten]) / 10) * 10)
    ket_qua[ten] = (gia_cu, tang_giam, gia_cu + tang_giam)

# Khuyến nghị nhanh theo Xăng RON95-III
ron95_delta = ket_qua["Xăng RON95-III"][1]
if ron95_delta >= 200:
    st.warning(
        f"📈 **Khuyến nghị:** Xăng RON95 dự báo tăng khoảng **+{ron95_delta:,} đ/lít** "
        "(chưa tính Quỹ BOG). Nên đổ đầy bình trước 15h Thứ Năm."
    )
elif ron95_delta <= -200:
    st.success(
        f"📉 **Khuyến nghị:** Xăng RON95 dự báo giảm khoảng **{ron95_delta:,} đ/lít** "
        "(chưa tính Quỹ BOG). Nếu chưa gấp, chờ sau 15h Thứ Năm hãy đổ."
    )
else:
    st.info(
        f"➖ **Khuyến nghị:** Giá xăng biến động nhẹ (**{ron95_delta:+,} đ/lít**). "
        "Bạn có thể đổ bình thường theo nhu cầu."
    )

# 3 thẻ giá nằm ngang
cot1, cot2, cot3 = st.columns(3)
for cot, (ten, (gia_cu, tang_giam, gia_moi)) in zip([cot1, cot2, cot3], ket_qua.items()):
    cot.metric(
        label=ten,
        value=f"{gia_moi:,} đ",
        delta=f"{tang_giam:+,} đ/lít",
        delta_color="inverse",
    )

st.caption(
    f"Biên độ tham khảo nếu có trích/chi Quỹ BOG (RON95): "
    f"**{ron95_delta - 200:+,} đ** đến **{ron95_delta + 200:+,} đ/lít**"
)

st.divider()

# Biểu đồ giá dầu thô Brent 30 ngày
st.subheader("Diễn biến giá dầu thô Brent (USD/thùng — 30 ngày)")
if not brent.empty:
    st.line_chart(brent)

# Công cụ tính chênh lệch theo dung tích bình
st.subheader("🧮 Tính nhanh chênh lệch chi phí cho xe của bạn")
so_lit = st.slider("Dung tích bình xăng xe bạn (lít):", min_value=3, max_value=70, value=5)
chenh_tien = so_lit * ron95_delta
st.write(
    f"Với bình **{so_lit} lít** (Xăng RON95-III), kỳ tới ước tính chênh lệch khoảng "
    f"**{chenh_tien:+,} VNĐ**."
)

st.caption(
    f"Tỷ giá USD/VND: {ty_gia:,.0f} đ ({nguon_fx}) | Số liệu chỉ mang tính tham khảo, "
    "không thay thế thông báo chính thức của Liên Bộ Công Thương – Tài chính."
)
