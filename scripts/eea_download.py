"""
eea_download.py

Downloads EEA station observations (NO2, CO, SO2, O3, PM2.5) and keeps the
automatic stations around each city.

Data set: verified data up to 2025, unverified (up-to-date) data from 2026.
The winter 2025/26 maps need both years.

Usage
  python scripts/eea_download.py 2025               all countries of the three cities
  python scripts/eea_download.py 2026
  python scripts/eea_download.py 2025 FR            other countries, by ISO code
Writes eea_obs/raw_<year>/<ISO>/*.parquet and eea_obs/<City>_obs<year>.csv
"""

import sys
import time
from pathlib import Path

import airbase
import pandas as pd

OUT_DIR = Path("eea_obs")
YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
SOURCE = "Historical" if YEAR <= 2012 else ("Verified" if YEAR <= 2025 else "Unverified")
POLLUTANTS = ["NO2", "CO", "SO2", "O3", "PM2.5"]
COUNTRIES = sys.argv[2:] or ["CY", "IT", "DE", "BE", "NL", "LU"]
COUNTRY_NAME = {"CY": "Cyprus", "IT": "Italy", "DE": "Germany", "BE": "Belgium", "NL": "Netherlands", "LU": "Luxembourg", "FR": "France"}
# EEA numeric pollutant codes (vocabulary at dd.eionet.europa.eu/vocabulary/aq/pollutant);
# the "Pollutant" column in the downloaded files is this code, not a name.
POLLUTANT_CODE = {1: "SO2", 5: "PM10", 7: "O3", 8: "NO2", 10: "CO", 6001: "PM2.5"}
# Boxes in degrees that contain each training domain; Earth Engine clips to the exact domain later
CITY_BOX = {
    "Limassol": dict(country="CY", lat=(33.9, 35.5), lon=(32.0, 34.2)),
    "Perugia": dict(country="IT", lat=(41.9, 44.3), lon=(11.0, 13.9)),
    "Aachen": dict(country="DE", lat=(49.6, 51.9), lon=(4.4, 7.8)),
}


def main():
    OUT_DIR.mkdir(exist_ok=True)
    client = airbase.AirbaseClient()

    print(f"Dataset: {SOURCE} (year {YEAR})")
    print("Downloading station metadata")
    client.download_metadata(OUT_DIR / "metadata.csv")
    meta = pd.read_csv(OUT_DIR / "metadata.csv", low_memory=False)
    # Column names follow the EEA metadata schema; adjust if the download changes them.
    # "Country" holds the full country name (e.g. "Germany"), not an ISO code.
    meta = meta.rename(columns={
        "Air Quality Station EoI Code": "station_id",
        "Longitude": "lon", "Latitude": "lat",
        "Air Quality Station Type": "station_type",
    })[["Country", "station_id", "lon", "lat", "station_type"]].drop_duplicates("station_id")

    # The file-naming and Samplingpoint format differs by country (confirmed: CY uses
    # "SPO-CY0002R_...", DE uses "SPO.DE_DENW094_...", IT uses "SPO.IT0063A_..."), so
    # instead of parsing each pattern, match the longest known EoI code that appears
    # as a substring of the Samplingpoint string.
    codes_by_country = {
        iso: sorted(meta.loc[meta.Country == name, "station_id"].unique(), key=len, reverse=True)
        for iso, name in COUNTRY_NAME.items()
    }

    def match_station_id(samplingpoint, iso):
        for code in codes_by_country.get(iso, []):
            if code in samplingpoint:
                return code
        return None

    print("Downloading hourly observations (can take a while)")
    raw_dir = OUT_DIR / f"raw_{YEAR}"
    raw_dir.mkdir(parents=True, exist_ok=True)  # airbase.download() requires the folder to exist
    for attempt in range(12):  # finished files are skipped, so a retry continues after a lost connection
        try:
            airbase.AirbaseClient().request(SOURCE, *COUNTRIES, poll=POLLUTANTS).download(raw_dir)
            break
        except Exception as err:
            print(f"  attempt {attempt + 1} stopped: {type(err).__name__}")
            time.sleep(15)

    # Files are Parquet (not CSV); a station/pollutant can split across several files, so glob both.
    files = sorted(raw_dir.rglob("*.parquet")) + sorted(raw_dir.rglob("*.csv"))
    if not files:
        print(f"No downloaded files found in {raw_dir}. Check the download step above for errors.")
        return

    rows = []
    bad = 0
    for f in files:
        try:
            d = (pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f))
        except Exception as e:
            bad += 1
            if bad == 1:
                print(f"  first read failure ({f.name}): {e}")
            continue
        cols = {c.lower(): c for c in d.columns}
        need = ["samplingpoint", "pollutant", "start", "value", "validity"]
        if not all(c in cols for c in need):
            bad += 1
            continue
        d = d.rename(columns={cols[c]: c.capitalize() if c != "samplingpoint" else "Samplingpoint" for c in need})
        d = d[d.Validity > 0]
        if d.empty:
            continue
        iso = f.parent.name  # raw/<CY|IT|DE>/<file>
        sp = str(d.Samplingpoint.iloc[0])
        station_id = match_station_id(sp, iso)
        if station_id is None:
            print(f"  {f.name}: could not match Samplingpoint '{sp}' to a known {iso} station, skipped")
            continue
        d["station_id"] = station_id
        d["time"] = pd.to_datetime(d.Start, utc=True, errors="coerce")
        d = d[d.time.dt.year == YEAR]
        if d.empty:
            continue
        d["pollutant"] = d.Pollutant.map(POLLUTANT_CODE)
        unmapped = d.pollutant.isna().sum()
        if unmapped:
            print(f"  {f.name}: {unmapped} row(s) with an unrecognised pollutant code, dropped")
        rows.append(d.dropna(subset=["pollutant"])[["station_id", "time", "pollutant", "Value"]]
                    .rename(columns={"Value": "value"}))

    if bad:
        print(f"{bad} of {len(files)} downloaded files were unreadable or missing expected columns, skipped")
    if not rows:
        print(f"Read {len(files) - bad} files but none had {YEAR} data. Check SOURCE covers that year.")
        return
    obs = pd.concat(rows, ignore_index=True).merge(meta, on="station_id", how="left")

    for city, box in CITY_BOX.items():
        d = obs[(obs.lon.between(*box["lon"])) & (obs.lat.between(*box["lat"]))]
        d.to_csv(OUT_DIR / f"{city}_obs{YEAR}.csv", index=False)
        n_st = d.station_id.nunique()
        print(f"{city}: {n_st} station(s), {len(d):,} rows, pollutants {sorted(d.pollutant.unique())}")
        if n_st == 0:
            print(f"  no stations matched the {city} box; check CITY_BOX or the metadata column names")


if __name__ == "__main__":
    main()
