/*
  Smart Forest Fire Detection & Early Warning System (ESP32)
  BS Software Engineering, 7th Semester - Fatima Jinnah Women University

  Pins (same as the team's real hardware):
    DHT22  -> GPIO 4      MQ-2 AO -> GPIO 34 (via 10k/20k divider on real board)
    Flame  -> GPIO 27     Buzzer  -> GPIO 26
    Green  -> GPIO 25     Yellow  -> GPIO 33     Red -> GPIO 23

  Wokwi libraries: DHT sensor library, Adafruit Unified Sensor, ArduinoJson
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <time.h>

// ======================= 1. SETTINGS YOU CHANGE =======================
const char* WIFI_SSID = "Totoro";   // real hardware: your WiFi / hotspot name
const char* WIFI_PASS = "audionig";              // real hardware: your WiFi password

String TS_CHANNEL_ID = "3630875";   // ThingSpeak Channel ID   (leave "" to skip ThingSpeak)
String TS_WRITE_KEY  = "D9KZYGRC920NLU3W";   // ThingSpeak Write API Key
String NTFY_TOPIC    = "fjwu-margalla-fire-854255";  // subscribe to this exact topic in the ntfy app (leave "" to skip)

const char* NODE_NAME = "Margalla Node 1";
const float NODE_LAT = 33.74, NODE_LON = 73.03;

const bool FLAME_ACTIVE_LOW = true;   // most flame modules output LOW when flame is seen
const int  DRY_MODE = 0;              // 0 = auto (April-June), 1 = always ON, 2 = always OFF
const int  WARMUP_SEC = 120;            // Wokwi: 5   |  real MQ-2: 120

// ======================= 2. PINS =======================
#define PIN_DHT    4
#define PIN_MQ2    34
#define PIN_FLAME  27
#define PIN_BUZZER 26
#define PIN_LED_G  25
#define PIN_LED_Y  33
#define PIN_LED_R  23

// ======================= 3. ML MODEL (Logistic Regression) =======================
// Inputs: Temperature (C), RH (%), Wind speed (km/h), Rain (mm)
// Final weights: Retrained on Pakistan dataset (Margalla + Murree/Ayubia, 2012-2026,
// 9,712 days / 325 fire days, balanced LR; ROC-AUC 0.799 on unseen 2021-2026 test set).
const float ML_MU[4] = {22.5990, 49.3656, 8.2107, 3.1554};
const float ML_SD[4] = { 7.1215, 17.5303, 3.9273, 9.1274};
const float ML_W[4]  = { 0.0292, -1.1771, 0.1884, -0.8088};
const float ML_B     = -0.8801;

// ======================= 4. SCORE THRESHOLDS (tune on real hardware) =======================
const float T_LOW = 25, T_HIGH = 45;      // temperature 25C -> 0 risk, 45C -> full
const float H_WET = 60, H_DRY = 15;       // humidity 60% -> 0 risk, 15% -> full
const int   SMOKE_RANGE = 1500;           // smoke above baseline that counts as full risk
const float RISE_MAX = 2.0;               // C per minute that counts as full risk
const float W_TEMP = 0.20, W_HUM = 0.20, W_SMOKE = 0.40, W_RISE = 0.20;
const float W_SENSOR = 0.75, W_ML = 0.25; // final = 75% sensors + 25% ML forecast
const float DRY_FACTOR = 1.15;
// "abnormal" limits used for the two-sensor agreement rule
const int   SMOKE_ABN = 300;
const float T_ABN = 38, RISE_ABN = 1.0, H_ABN = 25;

// ======================= 5. TIMING =======================
const unsigned long READ_MS        = 2000;      // read sensors
const unsigned long SEND_MS        = 20000;     // ThingSpeak (free plan: >= 15 s)
const unsigned long WEATHER_MS     = 1800000UL; // Open-Meteo every 30 min
const unsigned long CRIT_REPEAT_MS = 120000;    // repeat Critical alert every 2 min
const unsigned long WIFI_RETRY_MS  = 30000;
const unsigned long FLAME_CONFIRM_MS = 5000;    // flame alone must last 5 s

// ======================= GLOBALS =======================
DHT dht(PIN_DHT, DHT22);

int   smokeBaseline = 0;
int   smokeRange = SMOKE_RANGE, smokeAbn = SMOKE_ABN;   // adjusted after baseline
float T = NAN, H = NAN, rise = 0, sScore = 0, score = 0, mlProb = 0.5;
int   smokeRaw = 0, smokeRel = 0, agree = 0, level = 0, lastAlertLevel = 0;
bool  flame = false, flameConfirmed = false, dry = false;
float windKmh = NAN, rainMm = NAN;

const int HIST_N = 30;              // 30 x 2 s = 1 minute of temperature history
float tempHist[HIST_N]; int histIdx = 0, histCount = 0;

unsigned long flameSince = 0, tRead = 0, tSend = 0, tWeather = 0, tAlert = 0, tWifi = 0;
bool weatherFetchedOnce = false;
String pendingAlert = "";

struct Rec { time_t ts; float T, H; int smoke; bool flame; float rise, ml, score; int level; };
const int BUF_N = 200;
Rec buf[BUF_N]; int bufStart = 0, bufCount = 0;

const char* LEVEL_NAME[4] = {"LOW", "MODERATE", "HIGH", "CRITICAL"};

// ======================= HELPERS =======================
float clamp01(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

int readSmoke() {
  long s = 0;
  for (int i = 0; i < 10; i++) { s += analogRead(PIN_MQ2); delay(2); }
  return s / 10;
}

bool readFlame() {
  int v = digitalRead(PIN_FLAME);
  return FLAME_ACTIVE_LOW ? (v == LOW) : (v == HIGH);
}

bool timeValid() { return time(nullptr) > 1600000000; }

String timeStr() {
  if (!timeValid()) return "--:--";
  struct tm t; time_t now = time(nullptr); localtime_r(&now, &t);
  char b[20]; strftime(b, sizeof(b), "%d-%b %H:%M", &t); return String(b);
}

bool isDrySeason() {
  if (DRY_MODE == 1) return true;
  if (DRY_MODE == 2) return false;
  if (!timeValid()) return false;
  struct tm t; time_t now = time(nullptr); localtime_r(&now, &t);
  int m = t.tm_mon + 1;
  return m >= 4 && m <= 6;
}

String urlencode(const String& s) {
  String o; char h[4];
  for (size_t i = 0; i < s.length(); i++) {
    unsigned char c = s[i];
    if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += (char)c;
    else { sprintf(h, "%%%02X", c); o += h; }
  }
  return o;
}

// ======================= ML =======================
float mlPredict(float t, float h, float ws, float rain) {
  float x[4] = {t, h, ws, rain};
  float z = ML_B;
  for (int i = 0; i < 4; i++) z += ML_W[i] * (x[i] - ML_MU[i]) / ML_SD[i];
  return 1.0 / (1.0 + exp(-z));
}

// ======================= RISK SCORE =======================
float computeSensorScore(float t, float h, int sRel, float r) {
  float sT = clamp01((t - T_LOW) / (T_HIGH - T_LOW));
  float sH = clamp01((H_WET - h) / (H_WET - H_DRY));
  float sS = clamp01((float)sRel / smokeRange);
  float sR = clamp01(r / RISE_MAX);
  return 100.0 * (W_TEMP * sT + W_HUM * sH + W_SMOKE * sS + W_RISE * sR);
}

int countAgreement(float t, float h, int sRel, float r, bool f) {
  int n = 0;
  if (sRel > smokeAbn) n++;
  if (t > T_ABN)        n++;
  if (r > RISE_ABN)     n++;
  if (h < H_ABN)        n++;
  if (f)                n++;
  return n;
}

int scoreToLevel(float s) {
  if (s <= 30) return 0;
  if (s <= 60) return 1;
  if (s <= 80) return 2;
  return 3;
}

// ======================= OUTPUTS =======================
void updateLeds() {
  digitalWrite(PIN_LED_G, level == 0);
  digitalWrite(PIN_LED_Y, level == 1);
  digitalWrite(PIN_LED_R, level >= 2);
}

void updateBuzzer() {            // called every loop, non-blocking
  static bool on = false;
  bool want = false;
  if (level == 3) want = true;                              // continuous
  else if (level == 2) want = (millis() % 1000) < 200;      // short beep each second
  if (want && !on)  { tone(PIN_BUZZER, 2000); on = true; }
  if (!want && on)  { noTone(PIN_BUZZER); on = false; }
}

// ======================= WIFI =======================
void startWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting WiFi");
  for (int i = 0; i < 20 && WiFi.status() != WL_CONNECTED; i++) { delay(500); Serial.print("."); }
  Serial.println(WiFi.status() == WL_CONNECTED ? " connected" : " failed (running offline)");
  configTime(5 * 3600, 0, "pool.ntp.org", "time.google.com");   // Pakistan UTC+5
}

void keepWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  if (millis() - tWifi < WIFI_RETRY_MS) return;
  tWifi = millis();
  Serial.println("WiFi lost - reconnecting...");
  WiFi.disconnect(); WiFi.begin(WIFI_SSID, WIFI_PASS);
}

// ======================= OPEN-METEO =======================
void fetchWeather() {
  if (WiFi.status() != WL_CONNECTED) return;
  WiFiClientSecure c; c.setInsecure();
  HTTPClient http;
  String url = "https://api.open-meteo.com/v1/forecast?latitude=" + String(NODE_LAT, 4) +
               "&longitude=" + String(NODE_LON, 4) +
               "&current=wind_speed_10m&daily=precipitation_sum&timezone=Asia%2FKarachi&forecast_days=1";
  http.begin(c, url);
  int code = http.GET();
  if (code == 200) {
    JsonDocument doc;
    if (!deserializeJson(doc, http.getString())) {
      windKmh = doc["current"]["wind_speed_10m"] | NAN;
      rainMm  = doc["daily"]["precipitation_sum"][0] | NAN;
      weatherFetchedOnce = true;
      Serial.printf("Weather: wind %.1f km/h, rain %.1f mm\n", windKmh, rainMm);
    }
  } else Serial.printf("Weather fetch failed (%d)\n", code);
  http.end();
}

// ======================= NTFY PUSH ALERTS =======================
bool sendAlert(const String& title, const String& msg, const String& priority, const String& tags) {
  if (NTFY_TOPIC == "") return true;                        // not configured: skip
  if (WiFi.status() != WL_CONNECTED) return false;
  WiFiClientSecure c; c.setInsecure();
  HTTPClient http;
  http.begin(c, "https://ntfy.sh/" + NTFY_TOPIC);
  http.addHeader("Title", title);
  http.addHeader("Priority", priority);                     // default, high, urgent
  http.addHeader("Tags", tags);                             // e.g. fire, rotating_light, white_check_mark
  http.addHeader("Click", "https://maps.google.com/?q=" + String(NODE_LAT, 5) + "," + String(NODE_LON, 5));
  int code = http.POST(msg);
  http.end();
  Serial.printf("ntfy alert -> %d\n", code);
  return code == 200;
}

String buildAlert() {
  String m = String(NODE_NAME) + "  (" + timeStr() + ")\n";
  m += "Temp: " + String(T, 1) + " C | Humidity: " + String(H, 0) + "% | Rise: +" + String(rise, 1) + " C/min\n";
  m += "Smoke: +" + String(smokeRel) + " | Flame: " + String(flame ? "YES" : "no") + "\n";
  m += "ML fire prob: " + String(mlProb, 2) + (dry ? " | Dry-season ON" : "") + "\n";
  m += "Tap notification to open location on Google Maps.";
  return m;
}

void handleAlerts() {
  // 1) retry an alert that could not be sent while offline
  if (pendingAlert != "" && WiFi.status() == WL_CONNECTED) {
    if (sendAlert("Delayed Fire Alert (was offline)", pendingAlert, "high", "warning,fire")) {
      pendingAlert = "";
    }
  }
  // 2) level went UP to High/Critical
  if (level >= 2 && level > lastAlertLevel) {
    String title = String(LEVEL_NAME[level]) + " FIRE RISK (Score " + String((int)score) + "/100)";
    String prio  = (level == 3) ? "urgent" : "high";
    String tags  = (level == 3) ? "rotating_light,fire" : "fire";
    String m = buildAlert();
    if (!sendAlert(title, m, prio, tags)) {
      pendingAlert = "Raised at " + timeStr() + " while offline:\n" + m;
    }
    lastAlertLevel = level; tAlert = millis();
  }
  // 3) repeat while Critical
  else if (level == 3 && millis() - tAlert >= CRIT_REPEAT_MS) {
    String title = "CRITICAL FIRE RISK (Score " + String((int)score) + "/100)";
    sendAlert(title, buildAlert(), "urgent", "rotating_light,fire");
    tAlert = millis();
  }
  // 4) back to safe
  else if (lastAlertLevel >= 2 && level <= 1) {
    String title = String(NODE_NAME) + ": Risk Dropped to " + LEVEL_NAME[level];
    String msg   = "Score is now " + String((int)score) + "/100 at " + timeStr();
    sendAlert(title, msg, "default", "white_check_mark");
    lastAlertLevel = level;
  }
}

// ======================= THINGSPEAK + OFFLINE BUFFER =======================
void bufferPush(const Rec& r) {
  int idx = (bufStart + bufCount) % BUF_N;
  buf[idx] = r;
  if (bufCount < BUF_N) bufCount++; else bufStart = (bufStart + 1) % BUF_N; // overwrite oldest
}

bool tsSendNow(const Rec& r) {
  WiFiClient c; HTTPClient http;
  String url = "http://api.thingspeak.com/update?api_key=" + TS_WRITE_KEY +
    "&field1=" + String(r.T, 1) + "&field2=" + String(r.H, 1) + "&field3=" + String(r.smoke) +
    "&field4=" + String(r.flame ? 1 : 0) + "&field5=" + String(r.rise, 2) +
    "&field6=" + String(r.ml, 3) + "&field7=" + String(r.score, 1) + "&field8=" + String(r.level);
  http.begin(c, url);
  int code = http.GET();
  String body = http.getString();
  http.end();
  return code == 200 && body != "0";        // "0" = rejected (e.g. too fast)
}

bool tsBulkUpload() {                       // upload readings saved while offline
  JsonDocument doc;
  doc["write_api_key"] = TS_WRITE_KEY;
  JsonArray ups = doc["updates"].to<JsonArray>();
  int n = 0;
  for (int i = 0; i < bufCount; i++) {
    Rec& r = buf[(bufStart + i) % BUF_N];
    if (r.ts < 1600000000) continue;        // no valid clock -> cannot place in time
    JsonObject o = ups.add<JsonObject>();
    char t[30]; struct tm tmv; localtime_r(&r.ts, &tmv);
    strftime(t, sizeof(t), "%Y-%m-%dT%H:%M:%S+05:00", &tmv);
    o["created_at"] = t;
    o["field1"] = r.T; o["field2"] = r.H; o["field3"] = r.smoke; o["field4"] = r.flame ? 1 : 0;
    o["field5"] = r.rise; o["field6"] = r.ml; o["field7"] = r.score; o["field8"] = r.level;
    n++;
  }
  if (n == 0) { bufCount = 0; return true; }
  String body; serializeJson(doc, body);
  WiFiClient c; HTTPClient http;
  http.begin(c, "http://api.thingspeak.com/channels/" + TS_CHANNEL_ID + "/bulk_update.json");
  http.addHeader("Content-Type", "application/json");
  int code = http.POST(body);
  http.end();
  Serial.printf("Bulk upload of %d saved readings -> %d\n", n, code);
  if (code == 202 || code == 200) { bufCount = 0; bufStart = 0; return true; }
  return false;
}

void sendData() {
  Rec r = { time(nullptr), T, H, smokeRel, flame, rise, mlProb, score, level };
  if (TS_WRITE_KEY == "") return;
  if (WiFi.status() == WL_CONNECTED) {
    if (bufCount > 0) { bufferPush(r); tsBulkUpload(); return; }
    if (tsSendNow(r)) { Serial.println("ThingSpeak: sent"); return; }
  }
  bufferPush(r);
  Serial.printf("Offline: reading saved (%d in buffer)\n", bufCount);
}

// ======================= MAIN READ + SCORE CYCLE =======================
void readAndScore() {
  float t = dht.readTemperature(), h = dht.readHumidity();
  if (!isnan(t)) T = t;
  if (!isnan(h)) H = h;
  if (isnan(T) || isnan(H)) { Serial.println("DHT22 read failed"); return; }

  smokeRaw = readSmoke();
  smokeRel = max(0, smokeRaw - smokeBaseline);
  flame = readFlame();

  // rate of temperature rise over the last minute
  tempHist[histIdx] = T; histIdx = (histIdx + 1) % HIST_N;
  if (histCount < HIST_N) histCount++;
  float oldest = tempHist[(histIdx - histCount + HIST_N) % HIST_N];
  float minutes = (histCount - 1) * READ_MS / 60000.0;
  rise = (minutes > 0) ? (T - oldest) / max(minutes, 0.5f) : 0;
  if (rise < 0) rise = 0;

  // ML forecast (falls back to average wind / no rain if weather unavailable)
  float ws = isnan(windKmh) ? ML_MU[2] : windKmh;
  float rn = isnan(rainMm)  ? 0 : rainMm;
  mlProb = mlPredict(T, H, ws, rn);

  // flame confirmation
  if (flame) { if (flameSince == 0) flameSince = millis(); }
  else flameSince = 0;

  agree = countAgreement(T, H, smokeRel, rise, flame);
  dry = isDrySeason();
  sScore = computeSensorScore(T, H, smokeRel, rise);

  float s = W_SENSOR * sScore + W_ML * (mlProb * 100.0);
  if (dry) s *= DRY_FACTOR;
  if (s > 100) s = 100;
  if (agree < 2 && s > 60) s = 60;                    // two-sensor agreement rule
  flameConfirmed = flame && (agree >= 2 || millis() - flameSince >= FLAME_CONFIRM_MS);
  if (flameConfirmed) s = 100;                        // flame -> Critical
  score = s;
  level = scoreToLevel(score);

  Serial.printf("T=%.1fC H=%.0f%% Smoke=%d(+%d) Flame=%d Rise=%.2fC/min | sensor=%.0f ML=%.2f agree=%d dry=%d | SCORE=%.0f %s\n",
                T, H, smokeRaw, smokeRel, flame, rise, sScore, mlProb, agree, dry, score, LEVEL_NAME[level]);
}

// ======================= SETUP / LOOP =======================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_G, OUTPUT); pinMode(PIN_LED_Y, OUTPUT); pinMode(PIN_LED_R, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_FLAME, FLAME_ACTIVE_LOW ? INPUT_PULLUP : INPUT_PULLDOWN);
  analogReadResolution(12);
  dht.begin();

  // startup self-test: all LEDs + short beep
  digitalWrite(PIN_LED_G, HIGH); digitalWrite(PIN_LED_Y, HIGH); digitalWrite(PIN_LED_R, HIGH);
  tone(PIN_BUZZER, 2000); delay(300); noTone(PIN_BUZZER);

  startWifi();

  // MQ-2 warm-up and clean-air baseline
  Serial.printf("MQ-2 warm-up %d s (keep in clean air)...\n", WARMUP_SEC);
  long sum = 0; int n = 0;
  unsigned long t0 = millis();
  while (millis() - t0 < (unsigned long)WARMUP_SEC * 1000) { sum += readSmoke(); n++; delay(200); }
  smokeBaseline = sum / max(n, 1);
  // If the baseline is already high, there is little room left on the 0-4095 ADC,
  // so shrink the range so that smoke can still reach full risk.
  int headroom = 4095 - smokeBaseline;
  smokeRange = min(SMOKE_RANGE, max(200, headroom));
  smokeAbn   = min(SMOKE_ABN, smokeRange / 5);
  Serial.printf("Smoke baseline = %d  (range %d, abnormal > +%d)\n", smokeBaseline, smokeRange, smokeAbn);
  if (headroom < 1000) Serial.println("NOTE: baseline is high - start with less gas / clean air for better results");

  digitalWrite(PIN_LED_Y, LOW); digitalWrite(PIN_LED_R, LOW);
  fetchWeather(); tWeather = millis();
  Serial.println("System ready.");
}

void loop() {
  unsigned long now = millis();
  keepWifi();

  if (now - tRead >= READ_MS) {
    tRead = now;
    readAndScore();
    updateLeds();
    handleAlerts();
  }
  if (now - tSend >= SEND_MS) { tSend = now; sendData(); }
  if (now - tWeather >= WEATHER_MS || (!weatherFetchedOnce && now - tWeather >= 60000)) {
    tWeather = now; fetchWeather();
  }
  updateBuzzer();
}
