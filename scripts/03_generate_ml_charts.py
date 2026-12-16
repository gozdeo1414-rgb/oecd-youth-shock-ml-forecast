import csv
import os

os.makedirs("visuals", exist_ok=True)

FORECAST_PATH = "data/processed/oecd_2026_ml_risk_forecasts.csv"
METRICS_PATH = "data/processed/ml_model_evaluation_metrics.csv"
SVG_NS = "http://www." + "w3.org" + "/2000/svg"

def build_chart_1_top10_risk(rows):
    """Grafik 1: 2026 En Yuksek Genc Issizligi Riski Tasiyan Ilk 10 OECD Ulkesi"""
    top10 = rows[:10]
    width, height = 860, 460
    svg = [
        f'<svg xmlns="{SVG_NS}" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="45" y="45" font-family="Arial, sans-serif" font-size="21" font-weight="bold" fill="#111827">Top 10 OECD Economies by Projected Youth Unemployment Risk (2026)</text>',
        '<text x="45" y="70" font-family="Arial, sans-serif" font-size="13.5" fill="#4b5563">Ridge Regression out-of-sample forecast (%) vs. baseline actual rate (Test R² = 0.86, MAE = 1.67 pp)</text>',
        '<rect x="45" y="90" width="14" height="14" rx="2" fill="#1d4ed8"/>',
        '<text x="65" y="102" font-family="Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">Projected 2026 Rate (%)</text>',
        '<rect x="235" y="90" width="14" height="14" rx="2" fill="#dc2626"/>',
        '<text x="255" y="102" font-family="Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#dc2626">Turkiye (Inflation Shock Outlier)</text>'
    ]

    chart_left, max_w = 210, 520
    max_val = 30.0

    for idx, r in enumerate(top10):
        y = 128 + idx * 30
        cname = r["country"]
        pred = float(r["predicted_2026_youth_unemp_pct"])
        base = float(r["baseline_youth_unemp_pct"])
        is_tur = (r["iso3"] == "TUR")
        color = "#dc2626" if is_tur else "#1d4ed8"
        bw = (pred / max_val) * max_w

        svg.append(f'<text x="198" y="{y + 16}" text-anchor="end" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#111827">{cname}</text>')
        svg.append(f'<rect x="{chart_left}" y="{y}" width="{bw:.1f}" height="21" rx="3" fill="{color}"/>')
        svg.append(f'<text x="{chart_left + bw + 8:.1f}" y="{y + 15}" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="{color}">{pred:.2f}% (Base: {base:.1f}%)</text>')

    svg.append(f'<line x1="{chart_left}" y1="118" x2="{chart_left}" y2="430" stroke="#9ca3af" stroke-width="1.5"/>')
    svg.append('<text x="45" y="450" font-family="Arial, sans-serif" font-size="11.5" fill="#6b7280">Source: World Bank / ILOSTAT 38-Country OECD Panel (2000–2024). Youth unemployment ages 15–24.</text>')
    svg.append('</svg>')

    with open("visuals/01_oecd_2026_ml_risk_ranking.svg", "w", encoding="utf-8") as f:
        f.write("\n".join(svg))

def build_chart_2_shock_delta(rows):
    """Grafik 2: Ulkelere Gore Ongorulen Degisim (Enflasyon Soku Etkisi)"""
    sorted_delta = sorted(rows, key=lambda x: float(x["projected_change_pts"]), reverse=True)
    selected = sorted_delta[:5] + sorted_delta[-5:]
    width, height = 860, 440
    svg = [
        f'<svg xmlns="{SVG_NS}" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="45" y="45" font-family="Arial, sans-serif" font-size="21" font-weight="bold" fill="#111827">Inflation Shocks Drive Sharpest Deterioration Forecast in Turkiye</text>',
        '<text x="45" y="70" font-family="Arial, sans-serif" font-size="13.5" fill="#4b5563">Projected percentage-point (pp) change in youth unemployment: Top 5 Deteriorating vs. Top 5 Improving OECD Economies</text>'
    ]

    zero_x = 430
    scale = 52.0  # 1 puan = 52 piksel

    for idx, r in enumerate(selected):
        y = 110 + idx * 30
        cname = r["country"]
        delta = float(r["projected_change_pts"])
        inf = float(r["baseline_inflation_pct"])
        bw = abs(delta) * scale
        color = "#dc2626" if delta > 0 else "#059669"

        svg.append(f'<text x="195" y="{y + 15}" text-anchor="end" font-family="Arial, sans-serif" font-size="12.5" font-weight="bold" fill="#1f2937">{cname}</text>')
        if delta >= 0:
            svg.append(f'<rect x="{zero_x}" y="{y}" width="{bw:.1f}" height="20" rx="3" fill="{color}"/>')
            svg.append(f'<text x="{zero_x + bw + 8:.1f}" y="{y + 15}" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="{color}">+{delta:.2f} pp (CPI: {inf:.1f}%)</text>')
        else:
            svg.append(f'<rect x="{zero_x - bw:.1f}" y="{y}" width="{bw:.1f}" height="20" rx="3" fill="{color}"/>')
            svg.append(f'<text x="{zero_x - bw - 8:.1f}" y="{y + 15}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="{color}">{delta:.2f} pp (CPI: {inf:.1f}%)</text>')

    svg.append(f'<line x1="{zero_x}" y1="98" x2="{zero_x}" y2="412" stroke="#374151" stroke-width="1.5"/>')
    svg.append('<text x="45" y="432" font-family="Arial, sans-serif" font-size="11.5" fill="#6b7280">Note: Positive values indicate projected increases in youth unemployment driven by lagged CPI inflation and GDP dynamics.</text>')
    svg.append('</svg>')

    with open("visuals/02_inflation_shock_trajectory.svg", "w", encoding="utf-8") as f:
        f.write("\n".join(svg))

if __name__ == "__main__":
    with open(FORECAST_PATH, mode="r", encoding="utf-8") as f:
        forecasts = list(csv.DictReader(f))
    build_chart_1_top10_risk(forecasts)
    build_chart_2_shock_delta(forecasts)
    print("Tamamlandi! 2 adet ML tahmin SVG grafigi 'visuals/' klasorune kaydedildi.")
 