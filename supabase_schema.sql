-- 1. Bảng lưu giá bán lẻ chính thức mỗi kỳ điều hành (Vùng 1)
CREATE TABLE IF NOT EXISTS retail_prices (
    id BIGSERIAL PRIMARY KEY,
    effective_date DATE NOT NULL,
    product TEXT NOT NULL,           -- 'E5RON92', 'RON95-III', 'DO 0.05S'
    price_zone1 INTEGER NOT NULL,
    price_change INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (effective_date, product)
);

-- 2. Bảng lưu dữ liệu thị trường thế giới & tỷ giá theo ngày
CREATE TABLE IF NOT EXISTS market_data (
    trade_date DATE PRIMARY KEY,
    rbob_usd_gal NUMERIC(10, 4),
    ho_usd_gal NUMERIC(10, 4),
    brent_usd_bbl NUMERIC(10, 2),
    usd_vnd NUMERIC(10, 2),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Bảng lưu kết quả dự báo mới nhất cho kỳ điều hành sắp tới
CREATE TABLE IF NOT EXISTS forecasts (
    id BIGSERIAL PRIMARY KEY,
    target_date DATE NOT NULL,
    product TEXT NOT NULL,
    current_price INTEGER NOT NULL,
    predicted_change INTEGER NOT NULL,
    predicted_price INTEGER NOT NULL,
    bog_low_change INTEGER,
    bog_high_change INTEGER,
    advice TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (target_date, product)
);

-- 4. Bảng tự động đối chiếu sai số giữa Dự báo và Thực tế
CREATE TABLE IF NOT EXISTS accuracy_logs (
    id BIGSERIAL PRIMARY KEY,
    effective_date DATE NOT NULL,
    product TEXT NOT NULL,
    predicted_change INTEGER NOT NULL,
    actual_change INTEGER NOT NULL,
    error_vnd INTEGER GENERATED ALWAYS AS (ABS(predicted_change - actual_change)) STORED,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (effective_date, product)
);

-- Dữ liệu khởi tạo mẫu (sửa lại đúng ngày & giá mới nhất trước khi chạy)
INSERT INTO retail_prices (effective_date, product, price_zone1, price_change) VALUES
    ('2026-12-17', 'E5RON92',   19850, 0),
    ('2026-12-17', 'RON95-III', 20600, 0),
    ('2026-12-17', 'DO 0.05S',  18900, 0)
ON CONFLICT (effective_date, product) DO NOTHING;

-- Phân quyền: cho phép đọc công khai, chỉ Service Role Key mới được ghi
ALTER TABLE retail_prices ENABLE ROW LEVEL SECURITY;
ALTER TABLE market_data ENABLE ROW LEVEL SECURITY;
ALTER TABLE forecasts ENABLE ROW LEVEL SECURITY;
ALTER TABLE accuracy_logs ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Public read retail_prices" ON retail_prices;
DROP POLICY IF EXISTS "Public read market_data" ON market_data;
DROP POLICY IF EXISTS "Public read forecasts" ON forecasts;
DROP POLICY IF EXISTS "Public read accuracy_logs" ON accuracy_logs;

CREATE POLICY "Public read retail_prices" ON retail_prices FOR SELECT USING (true);
CREATE POLICY "Public read market_data" ON market_data FOR SELECT USING (true);
CREATE POLICY "Public read forecasts" ON forecasts FOR SELECT USING (true);
CREATE POLICY "Public read accuracy_logs" ON accuracy_logs FOR SELECT USING (true);
