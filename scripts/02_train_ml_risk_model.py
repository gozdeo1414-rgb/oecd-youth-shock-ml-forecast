import csv
import math
import os
from collections import defaultdict

os.makedirs("data/processed", exist_ok=True)

INPUT_PATH = "data/raw/oecd_38_macro_youth_panel_2000_2025.csv"
OUTPUT_FORECAST = "data/processed/oecd_2026_ml_risk_forecasts.csv"
OUTPUT_METRICS = "data/processed/ml_model_evaluation_metrics.csv"

def parse_float(val):
    try:
        if val is None or str(val).strip() == "":
            return None
        return float(val)
    except ValueError:
        return None

def transpose(M):
    return [list(row) for row in zip(*M)]

def matmul(A, B):
    rows_A, cols_A = len(A), len(A[0])
    cols_B = len(B[0])
    res = [[0.0] * cols_B for _ in range(rows_A)]
    for i in range(rows_A):
        for k in range(cols_A):
            aik = A[i][k]
            for j in range(cols_B):
                res[i][j] += aik * B[k][j]
    return res

def invert_matrix(M):
    """Gauss-Jordan eliminasyonu ile matris tersi alma"""
    n = len(M)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(M)]
    for i in range(n):
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            for r in range(i + 1, n):
                if abs(aug[r][i]) > 1e-12:
                    aug[i], aug[r] = aug[r], aug[i]
                    pivot = aug[i][i]
                    break
        for j in range(2 * n):
            aug[i][j] /= pivot
        for r in range(n):
            if r != i:
                factor = aug[r][i]
                for j in range(2 * n):
                    aug[r][j] -= factor * aug[i][j]
    return [row[n:] for row in aug]

def fit_ridge_regression(X, y, alpha=1.0):
    """beta = (X^T X + alpha*I)^(-1) X^T y (Intercept duzenlilesmeye dahil degil)"""
    XT = transpose(X)
    XTX = matmul(XT, X)
    p = len(XTX)
    for j in range(1, p):
        XTX[j][j] += alpha
    XTX_inv = invert_matrix(XTX)
    y_col = [[val] for val in y]
    XTy = matmul(XT, y_col)
    beta_col = matmul(XTX_inv, XTy)
    return [b[0] for b in beta_col]

def predict(X, beta):
    return [sum(xij * bj for xij, bj in zip(row, beta)) for row in X]

if __name__ == "__main__":
    with open(INPUT_PATH, mode="r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    by_country = defaultdict(dict)
    country_names = {}
    for r in raw_rows:
        iso = r["iso3"]
        yr = int(r["year"])
        country_names[iso] = r["country"]
        by_country[iso][yr] = {
            "u": parse_float(r["youth_unemployment_pct"]),
            "inf": parse_float(r["inflation_cpi_pct"]),
            "gdp": parse_float(r["gdp_growth_pct"]),
            "ter": parse_float(r["tertiary_enrollment_pct"])
        }

    # Gecikmeli ozellikler (t-1 -> t tahmin modeli) olustur
    dataset = []
    for iso, years_dict in sorted(by_country.items()):
        # Eksik yuksekogretim degerleri icin ulke ici en yakin degeri tasi (forward/backward fill)
        last_ter = 55.0
        for yr in sorted(years_dict.keys()):
            if years_dict[yr]["ter"] is not None:
                last_ter = years_dict[yr]["ter"]
            else:
                years_dict[yr]["ter"] = last_ter

        for yr in range(2001, 2025):
            curr = years_dict.get(yr, {})
            prev = years_dict.get(yr - 1, {})
            if curr.get("u") is not None and prev.get("u") is not None and prev.get("inf") is not None and prev.get("gdp") is not None:
                dataset.append({
                    "iso3": iso,
                    "country": country_names[iso],
                    "year": yr,
                    "y_target": curr["u"],
                    "x_lag_u": prev["u"],
                    "x_lag_inf": prev["inf"],
                    "x_lag_gdp": prev["gdp"],
                    "x_lag_ter": prev["ter"]
                })

    # Zamansal Train / Test Bolunmesi (Train: <= 2021, Test: 2022-2024)
    train_set = [d for d in dataset if d["year"] <= 2021]
    test_set = [d for d in dataset if d["year"] >= 2022]

    def build_X(rows):
        return [[1.0, r["x_lag_u"], r["x_lag_inf"], r["x_lag_gdp"], r["x_lag_ter"]] for r in rows]

    X_train = build_X(train_set)
    y_train = [r["y_target"] for r in train_set]
    X_test = build_X(test_set)
    y_test = [r["y_target"] for r in test_set]

    beta = fit_ridge_regression(X_train, y_train, alpha=5.0)
    preds_test = predict(X_test, beta)

    rmse = math.sqrt(sum((yt - yp) ** 2 for yt, yp in zip(y_test, preds_test)) / len(y_test))
    mae = sum(abs(yt - yp) for yt, yp in zip(y_test, preds_test)) / len(y_test)
    mean_y = sum(y_test) / len(y_test)
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_test)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_test, preds_test))
    r2_test = 1.0 - (ss_res / ss_tot)

    # Tum veriyle nihai modeli egit ve 2026 risk projeksiyonu uret
    X_all = build_X(dataset)
    y_all = [r["y_target"] for r in dataset]
    beta_final = fit_ridge_regression(X_all, y_all, alpha=5.0)

    forecasts = []
    for iso, years_dict in sorted(by_country.items()):
        # En son mevcut tam yili bul (2024 veya 2023)
        valid_yrs = [y for y in [2024, 2023] if years_dict.get(y, {}).get("u") is not None and years_dict.get(y, {}).get("inf") is not None]
        if not valid_yrs:
            continue
        base_yr = valid_yrs[0]
        base = years_dict[base_yr]
        gdp_val = base["gdp"] if base["gdp"] is not None else 2.0
        ter_val = base["ter"] if base["ter"] is not None else 60.0

        feat = [1.0, base["u"], base["inf"], gdp_val, ter_val]
        pred_2026 = round(predict([feat], beta_final)[0], 2)
        change_pts = round(pred_2026 - base["u"], 2)

        # Risk Katmani Siniflandirmasi
        if pred_2026 >= 20.0:
            risk_tier = "Severe_Structural_Risk"
        elif pred_2026 >= 13.0:
            risk_tier = "Elevated_Vulnerability"
        else:
            risk_tier = "Resilient_Low_Risk"

        forecasts.append({
            "iso3": iso,
            "country": country_names[iso],
            "baseline_year": base_yr,
            "baseline_youth_unemp_pct": round(base["u"], 2),
            "baseline_inflation_pct": round(base["inf"], 2),
            "baseline_gdp_growth_pct": round(gdp_val, 2),
            "tertiary_enrollment_pct": round(ter_val, 2),
            "predicted_2026_youth_unemp_pct": pred_2026,
            "projected_change_pts": change_pts,
            "risk_tier": risk_tier
        })

    forecasts.sort(key=lambda x: x["predicted_2026_youth_unemp_pct"], reverse=True)

    with open(OUTPUT_FORECAST, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(forecasts[0].keys()))
        writer.writeheader()
        writer.writerows(forecasts)

    with open(OUTPUT_METRICS, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["train_n", "test_n", "test_rmse", "test_mae", "test_r2", "coef_intercept", "coef_lag_unemp", "coef_lag_inf", "coef_lag_gdp", "coef_lag_tertiary"])
        writer.writeheader()
        writer.writerow({
            "train_n": len(train_set),
            "test_n": len(test_set),
            "test_rmse": round(rmse, 3),
            "test_mae": round(mae, 3),
            "test_r2": round(r2_test, 4),
            "coef_intercept": round(beta_final[0], 4),
            "coef_lag_unemp": round(beta_final[1], 4),
            "coef_lag_inf": round(beta_final[2], 4),
            "coef_lag_gdp": round(beta_final[3], 4),
            "coef_lag_tertiary": round(beta_final[4], 4)
        })

    print("\n" + "="*82)
    print(f"OUT-OF-SAMPLE TEST PERFORMANSI (2022-2024): R2 = {r2_test:.4f} | RMSE = {rmse:.2f} puan | MAE = {mae:.2f} puan")
    print("="*82)
    print("2026 EN YUKSEK GENC ISSIZLIGI RISKI TASIYAN ILK 8 OECD ULKESI:")
    for i, row in enumerate(forecasts[:8], start=1):
        print(f"{i}. {row['country']:<18} ({row['iso3']}) -> Tahmin: %{row['predicted_2026_youth_unemp_pct']:<5} (Baz: %{row['baseline_youth_unemp_pct']}, Enf: %{row['baseline_inflation_pct']})")
    print("="*82)
 