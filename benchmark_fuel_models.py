import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

LITERS_PER_GALLON = 3.785411784
PASS_THROUGH_RON95 = 1.24


def generate_realistic_vn_fuel_data(n_weeks: int = 220, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-09-01", periods=n_weeks, freq="W-THU")

    brent = np.zeros(n_weeks)
    rbob = np.zeros(n_weeks)
    fx = np.zeros(n_weeks)
    brent[0], rbob[0], fx[0] = 82.0, 2.35, 24200.0

    for t in range(1, n_weeks):
        shock = 0.0
        if t == 155:
            shock = 14.5
        elif t == 185:
            shock = -11.0

        brent[t] = np.clip(brent[t - 1] + rng.normal(0, 2.6) + shock, 52, 135)
        crack = 0.45 + 0.12 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 0.06)
        rbob[t] = np.clip((brent[t] / 42.0) + crack, 1.4, 4.3)
        fx[t] = np.clip(fx[t - 1] + rng.normal(8, 65), 23200, 26500)

    df = pd.DataFrame({"date": dates, "brent_curr": brent, "rbob_curr": rbob, "fx_curr": fx})
    df["brent_prev"] = df["brent_curr"].shift(1)
    df["rbob_prev"] = df["rbob_curr"].shift(1)
    df["fx_prev"] = df["fx_curr"].shift(1)

    df["rbob_late_momentum"] = rng.normal(0, 0.035, n_weeks) + 0.25 * (df["rbob_curr"] - df["rbob_prev"])
    df["rbob_vol_7d"] = np.abs(rng.normal(0.025, 0.015, n_weeks)) + 0.15 * np.abs(df["rbob_curr"] - df["rbob_prev"])
    df["crack_spread_usd"] = df["rbob_curr"] * 42.0 - df["brent_curr"]
    df = df.dropna().reset_index(drop=True)

    df["formula_delta"] = (
        ((df["rbob_curr"] - df["rbob_prev"]) / LITERS_PER_GALLON)
        * df["fx_curr"]
        * PASS_THROUGH_RON95
    )

    actual_changes = []
    prev_resid = 0.0
    for _, row in df.iterrows():
        raw_vnd = (
            row["formula_delta"]
            + 950.0 * row["rbob_late_momentum"]
            + 4.5 * (row["crack_spread_usd"] - 19.0)
            - 0.18 * prev_resid
            + rng.normal(0, 75 + 650 * row["rbob_vol_7d"])
        )
        if raw_vnd > 500:
            raw_vnd = 500 + 0.65 * (raw_vnd - 500)
        elif raw_vnd < -500:
            raw_vnd = -500 + 0.65 * (raw_vnd + 500)

        actual = round(raw_vnd / 10) * 10
        actual_changes.append(actual)
        prev_resid = actual - row["formula_delta"]

    df["actual_change_vnd"] = actual_changes
    return df


def load_dataset(csv_path: str = "fuel_history.csv") -> pd.DataFrame:
    if os.path.exists(csv_path):
        print(f"[DATA] Đang nạp dữ liệu thật từ: {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if "formula_delta" not in df.columns:
            df["formula_delta"] = (
                ((df["rbob_curr"] - df["rbob_prev"]) / LITERS_PER_GALLON)
                * df["fx_curr"]
                * PASS_THROUGH_RON95
            )
    else:
        print(f"[DATA] Không thấy '{csv_path}' -> Tạo bộ dữ liệu mô phỏng chuẩn VN (220 kỳ tuần).")
        df = generate_realistic_vn_fuel_data(n_weeks=220)

    df["rbob_pct"] = (df["rbob_curr"] / df["rbob_prev"] - 1.0) * 100.0
    df["brent_pct"] = (df["brent_curr"] / df["brent_prev"] - 1.0) * 100.0
    df["fx_pct"] = (df["fx_curr"] / df["fx_prev"] - 1.0) * 100.0
    df["abs_formula"] = df["formula_delta"].abs()
    df["lag1_resid"] = (df["actual_change_vnd"] - df["formula_delta"]).shift(1)
    df["lag1_actual"] = df["actual_change_vnd"].shift(1)
    return df.dropna().reset_index(drop=True)


def build_quantile_gbdt(alpha: float, seed: int = 42):
    if HAS_CATBOOST:
        return CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha}",
            iterations=90,
            depth=3,
            learning_rate=0.06,
            l2_leaf_reg=6.0,
            random_seed=seed,
            verbose=0,
        )
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=alpha,
        max_iter=90,
        max_depth=3,
        learning_rate=0.06,
        l2_regularization=6.0,
        min_samples_leaf=10,
        random_state=seed,
    )


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_rival: np.ndarray,
    pred_champion: np.ndarray,
    loss_type: str = "mae",
) -> tuple[float, float]:
    e_r = y_true - pred_rival
    e_c = y_true - pred_champion
    d = (np.abs(e_r) - np.abs(e_c)) if loss_type == "mae" else ((e_r ** 2) - (e_c ** 2))

    n = len(d)
    if n <= 2:
        return 0.0, 1.0
    var_d = np.var(d, ddof=1)
    if var_d <= 1e-12:
        return 0.0, 1.0

    dm_hln = (np.mean(d) / np.sqrt(var_d / n)) * np.sqrt((n - 1) / n)
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=n - 1))
    return float(dm_hln), float(p_value)


def run_walk_forward_benchmark(df: pd.DataFrame, min_train: int = 80, cqr_cal_window: int = 25):
    n_total = len(df)
    if n_total < 25:
        raise ValueError(f"Cần tối thiểu 25 kỳ dữ liệu để chạy benchmark (hiện có {n_total}).")

    effective_min_train = min(min_train, max(15, int(n_total * 0.5)))

    feature_cols = [
        "formula_delta",
        "abs_formula",
        "rbob_pct",
        "brent_pct",
        "fx_pct",
        "rbob_late_momentum",
        "rbob_vol_7d",
        "crack_spread_usd",
        "lag1_resid",
        "lag1_actual",
    ]

    models = ["Naive_Zero", "Pure_Formula", "Econometric_Ridge", "Pure_CatBoost", "Hybrid_Residual_CQR"]
    preds = {m: {"q10": [], "q50": [], "q90": []} for m in models}
    y_actuals = []
    eval_dates = []
    cqr_scores = []
    alpha = 0.20
    z_80 = 1.28155

    print(f"[ENGINE] Gradient Boosting: {'CatBoost' if HAS_CATBOOST else 'HistGradientBoosting (sklearn)'}")
    print(f"[RUN] Expanding Walk-Forward từ kỳ {effective_min_train} đến {n_total - 1} ({n_total - effective_min_train} bước)...")

    for t in range(effective_min_train, n_total):
        train_df = df.iloc[:t]
        test_row = df.iloc[t : t + 1]

        X_tr = train_df[feature_cols].values
        y_tr = train_df["actual_change_vnd"].values
        f_tr = train_df["formula_delta"].values
        r_tr = y_tr - f_tr

        X_te = test_row[feature_cols].values
        y_te = float(test_row["actual_change_vnd"].iloc[0])
        f_te = float(test_row["formula_delta"].iloc[0])

        sig_naive = np.std(y_tr, ddof=1)
        preds["Naive_Zero"]["q50"].append(0.0)
        preds["Naive_Zero"]["q10"].append(-z_80 * sig_naive)
        preds["Naive_Zero"]["q90"].append(z_80 * sig_naive)

        sig_form = np.std(r_tr, ddof=1)
        preds["Pure_Formula"]["q50"].append(f_te)
        preds["Pure_Formula"]["q10"].append(f_te - z_80 * sig_form)
        preds["Pure_Formula"]["q90"].append(f_te + z_80 * sig_form)

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        ridge.fit(X_tr, y_tr)
        p_ridge = float(ridge.predict(X_te)[0])
        sig_ridge = np.std(y_tr - ridge.predict(X_tr), ddof=1)
        preds["Econometric_Ridge"]["q50"].append(p_ridge)
        preds["Econometric_Ridge"]["q10"].append(p_ridge - z_80 * sig_ridge)
        preds["Econometric_Ridge"]["q90"].append(p_ridge + z_80 * sig_ridge)

        cb_q10 = build_quantile_gbdt(0.10).fit(X_tr, y_tr)
        cb_q50 = build_quantile_gbdt(0.50).fit(X_tr, y_tr)
        cb_q90 = build_quantile_gbdt(0.90).fit(X_tr, y_tr)
        p10, p50, p90 = sorted([
            float(cb_q10.predict(X_te)[0]),
            float(cb_q50.predict(X_te)[0]),
            float(cb_q90.predict(X_te)[0]),
        ])
        preds["Pure_CatBoost"]["q10"].append(p10)
        preds["Pure_CatBoost"]["q50"].append(p50)
        preds["Pure_CatBoost"]["q90"].append(p90)

        huber = make_pipeline(StandardScaler(), HuberRegressor(alpha=10.0, max_iter=300))
        huber.fit(X_tr, r_tr)
        r_huber = float(huber.predict(X_te)[0])

        res_q10 = build_quantile_gbdt(0.10).fit(X_tr, r_tr)
        res_q50 = build_quantile_gbdt(0.50).fit(X_tr, r_tr)
        res_q90 = build_quantile_gbdt(0.90).fit(X_tr, r_tr)
        rq10 = float(res_q10.predict(X_te)[0])
        rq50 = float(res_q50.predict(X_te)[0])
        rq90 = float(res_q90.predict(X_te)[0])

        h_q50 = f_te + (0.40 * r_huber + 0.60 * rq50)
        h_q10_raw = min(h_q50, f_te + (0.30 * r_huber + 0.70 * rq10))
        h_q90_raw = max(h_q50, f_te + (0.30 * r_huber + 0.70 * rq90))

        if len(cqr_scores) >= 10:
            recent_scores = np.array(cqr_scores[-cqr_cal_window:])
            k = len(recent_scores)
            q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / k))
            q_conf = float(np.quantile(recent_scores, q_level))
        else:
            q_conf = 0.0

        preds["Hybrid_Residual_CQR"]["q10"].append(h_q10_raw - q_conf)
        preds["Hybrid_Residual_CQR"]["q50"].append(h_q50)
        preds["Hybrid_Residual_CQR"]["q90"].append(h_q90_raw + q_conf)

        cqr_scores.append(max(h_q10_raw - y_te, y_te - h_q90_raw))
        y_actuals.append(y_te)
        eval_dates.append(test_row["date"].iloc[0])

    burn_in = min(20, max(0, len(y_actuals) // 4))
    y_eval = np.array(y_actuals[burn_in:])
    print(f"[DONE] Chấm điểm trên {len(y_eval)} kỳ ({eval_dates[burn_in].strftime('%d/%m/%Y')} -> {eval_dates[-1].strftime('%d/%m/%Y')}).\n")

    rows = []
    eval_preds = {}
    for m in models:
        q10 = np.array(preds[m]["q10"][burn_in:])
        q50 = np.array(preds[m]["q50"][burn_in:])
        q90 = np.array(preds[m]["q90"][burn_in:])
        eval_preds[m] = q50

        mae = float(np.mean(np.abs(y_eval - q50)))
        rmse = float(np.sqrt(np.mean((y_eval - q50) ** 2)))
        ratio = rmse / mae if mae > 0 else np.nan

        da_all = float(np.mean(np.sign(q50) == np.sign(y_eval)) * 100.0)
        strong_mask = np.abs(y_eval) > 200
        da_strong = (
            float(np.mean(np.sign(q50[strong_mask]) == np.sign(y_eval[strong_mask])) * 100.0)
            if strong_mask.any()
            else np.nan
        )

        pb_avg = float(
            np.mean([
                pinball_loss(y_eval, q10, 0.10),
                pinball_loss(y_eval, q50, 0.50),
                pinball_loss(y_eval, q90, 0.90),
            ])
        )
        coverage = float(np.mean((y_eval >= q10) & (y_eval <= q90)) * 100.0)

        rows.append({
            "Model": m,
            "MAE (đ/lít)": round(mae, 1),
            "RMSE (đ/lít)": round(rmse, 1),
            "RMSE/MAE": round(ratio, 2),
            "DA All (%)": round(da_all, 1),
            "DA >200đ (%)": round(da_strong, 1),
            "Pinball Avg": round(pb_avg, 1),
            "PI 80% Cov (%)": round(coverage, 1),
        })

    res_df = pd.DataFrame(rows).sort_values("MAE (đ/lít)").reset_index(drop=True)
    print("=" * 98)
    print("BẢNG XẾP HẠNG BENCHMARK (WALK-FORWARD OUT-OF-SAMPLE)")
    print("=" * 98)
    print(res_df.to_string(index=False))
    print("=" * 98)

    print("\nKIỂM ĐỊNH DIEBOLD-MARIANO (Hybrid_Residual_CQR vs. Các đối thủ — MAE Loss)")
    print("-" * 98)
    champ = eval_preds["Hybrid_Residual_CQR"]
    champ_mae = float(np.mean(np.abs(y_eval - champ)))

    for rival_name in ["Pure_Formula", "Econometric_Ridge", "Pure_CatBoost", "Naive_Zero"]:
        rival = eval_preds[rival_name]
        rival_mae = float(np.mean(np.abs(y_eval - rival)))
        skill_pct = (1.0 - champ_mae / rival_mae) * 100.0 if rival_mae > 0 else 0.0
        dm_stat, p_val = diebold_mariano_test(y_eval, rival, champ, loss_type="mae")
        verdict = "THẮNG CÓ Ý NGHĨA THỐNG KÊ (p < 0.05)" if (dm_stat > 0 and p_val < 0.05) else "Chưa đủ bằng chứng p < 0.05"
        print(
            f"vs. {rival_name:<18} | Cải thiện MAE: {skill_pct:+6.2f}% | "
            f"DM-stat: {dm_stat:+6.2f} | p-value: {p_val:.4f} -> {verdict}"
        )
    print("-" * 98)


if __name__ == "__main__":
    dataset = load_dataset("fuel_history.csv")
    run_walk_forward_benchmark(dataset, min_train=80, cqr_cal_window=25)
