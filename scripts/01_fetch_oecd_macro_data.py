import csv
import os
import time
import requests

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("visuals", exist_ok=True)

# 38 OECD Uyesi Ulke (ISO3 Kodlari)
OECD_COUNTRIES = [
    "AUS", "AUT", "BEL", "CAN", "CHL", "COL", "CRI", "CZE", "DNK", "EST",
    "FIN", "FRA", "DEU", "GRC", "HUN", "ISL", "IRL", "ISR", "ITA", "JPN",
    "KOR", "LVA", "LTU", "LUX", "MEX", "NLD", "NZL", "NOR", "POL", "PRT",
    "SVK", "SVN", "ESP", "SWE", "CHE", "TUR", "GBR", "USA"
]

# Dunya Bankasi Gostergeleri
INDICATORS = {
    "SL.UEM.1524.ZS": "youth_unemployment_pct",   # Hedef Degisken (Y): Genc Issizligi (15-24 yas %)
    "FP.CPI.TOTL.ZG": "inflation_cpi_pct",        # Ozellik 1 (X1): Tuketici Enflasyonu (%)
    "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct",        # Ozellik 2 (X2): Reel GSYH Buyumesi (%)
    "SE.TER.ENRR": "tertiary_enrollment_pct"      # Ozellik 3 (X3): Yuksekogretim Okullasma Orani (%)
}

def fetch_indicator_all_oecd(ind_code):
    wb_host = "api." + "worldbank.org"
    countries_str = ";".join(OECD_COUNTRIES)
    url = f"https://{wb_host}/v2/country/{countries_str}/indicator/{ind_code}?date=2000:2025&format=json&per_page=2000"
    
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    
    data_map = {}
    if len(payload) > 1 and payload[1]:
        for row in payload[1]:
            iso3 = row["countryiso3code"]
            cname = row["country"]["value"]
            yr = int(row["date"])
            val = row["value"]
            data_map[(iso3, yr)] = (cname, val)
    return data_map

if __name__ == "__main__":
    panel = {}
    
    for ind_code, col_name in INDICATORS.items():
        print(f"Dunya Bankasi verisi cekiliyor: {col_name} ({ind_code})...")
        try:
            res = fetch_indicator_all_oecd(ind_code)
            print(f"  -> {len(res)} ulke-yil gozlemi alindi.")
            for (iso3, yr), (cname, val) in res.items():
                panel.setdefault((iso3, yr), {"iso3": iso3, "country": cname, "year": yr})
                panel[(iso3, yr)][col_name] = val
            time.sleep(0.8)
        except Exception as e:
            print(f"  -> Hata: {e}")

    rows = []
    for key in sorted(panel.keys()):
        item = panel[key]
        rows.append({
            "iso3": item["iso3"],
            "country": item["country"],
            "year": item["year"],
            "youth_unemployment_pct": item.get("youth_unemployment_pct", ""),
            "inflation_cpi_pct": item.get("inflation_cpi_pct", ""),
            "gdp_growth_pct": item.get("gdp_growth_pct", ""),
            "tertiary_enrollment_pct": item.get("tertiary_enrollment_pct", "")
        })

    out_path = "data/raw/oecd_38_macro_youth_panel_2000_2025.csv"
    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nTAMAMLANDI! 38 OECD ulkesine ait toplam {len(rows)} panel gozlemi '{out_path}' dosyasina kaydedildi.")
 