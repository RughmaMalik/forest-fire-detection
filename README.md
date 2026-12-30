# Smart Forest Fire Detection & Early Warning System (Software + ML)

BS Software Engineering, 7th Semester — Fatima Jinnah Women University

## Folder Structure
- `firmware/sketch.ino` — Complete ESP32 firmware (sensors, 0–100 risk score, two-sensor rule, flame override, ThingSpeak + offline bulk upload, ntfy push alerts, dry-season mode, on-node Logistic Regression ML predictor).
- `firmware/libraries.txt` — Libraries needed in Wokwi / Arduino IDE.
- `dashboard/app.py` — Live Streamlit web dashboard reading from ThingSpeak, with risk banner, KPI cards, live charts, node map, CSV export, and Demo Mode.
- `ml/data/` — Raw and cleaned CSV datasets (Algerian Forest Fires + NASA FIRMS + Open-Meteo Pakistan dataset).
- `ml/01_clean_algeria.py` — Cleans the Algerian dataset to 4 weather features (`Temperature, RH, Ws, Rain`).
- `ml/02_build_pakistan.py` — Filters NASA FIRMS hotspots, downloads Open-Meteo ERA5 weather (2012–2026), builds `pakistan_full.csv`, and saves the monthly hotspot chart.
- `ml/03_train_evaluate.py` — Runs experiments E1–E5 (Algeria CV, Algeria→Pakistan zero-shot, recalibration, Pakistan retrain, dry-season feature), saves metrics, plots, and ESP32 weights.
- `ml/plots/` — Report-ready PNG charts.
- `ml/results/` — `metrics_summary.csv` and `lr_weights.json`.

## Handover to Hardware Teammate
1. Open `firmware/sketch.ino` in Arduino IDE 2.
2. Install board **esp32 by Espressif** and libraries: **DHT sensor library**, **Adafruit Unified Sensor**, **ArduinoJson**.
3. Update the top config lines:
   - `WIFI_SSID` and `WIFI_PASS` (your WiFi or mobile hotspot)
   - `WARMUP_SEC = 120` (2-minute warm-up for the real MQ-2 sensor)
   - `TS_CHANNEL_ID`, `TS_WRITE_KEY`, `NTFY_TOPIC` (if you want a custom topic name)
4. Select **ESP32 Dev Module** and the COM port, then click **Upload**.
