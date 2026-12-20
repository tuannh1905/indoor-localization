/*
 * ======================================================================================
 * NODE TAG: ESP32-S3 - QUÉT BLE & THỐNG KÊ ON-CHIP [MED, MAX, IQR, CNT] (400ms / 2.5Hz)
 * Tương thích: ESP32 Arduino Core v4.0.0 (#include <BLE.h>) + PubSubClient
 * ======================================================================================
 * NÂNG CẤP PHẦN CỨNG (LEVEL 1):
 * 1. Ưu tiên anten cho BLE (`ESP_COEX_PREFER_BT`) + tắt ping-pong MQTT ACK (`ENABLE_RTT_ACK = 0`)
 *    để cắt mạnh xung đột Wi-Fi <-> BLE và triệt tiêu rớt gói NULL.
 * 2. Tăng cửa sổ gom mẫu từ 200ms -> 400ms (2.5 Hz): mỗi cửa sổ thu ~8–12 gói/Anchor phủ
 *    đủ cả 3 kênh quảng bá BLE (37/38/39), đồng thời giảm một nửa tần suất phát Wi-Fi.
 * 3. Lọc thống kê trực tiếp trên chip ESP32-S3 bằng mảng tĩnh 72 byte (không cấp phát heap):
 *    xuất `rssi` (Median), `rssi_max` (Upper-Envelope), `rssi_iqr` (p75 - p25), `counts`.
 * 4. Tăng `SCAN_DURATION_MS` lên 300.000ms (5 phút) để loại bỏ đơ quét 3–5 giây mỗi 30 giây.
 * 5. Định dạng JSON bằng buffer tĩnh `char payload[512]` + `snprintf` (tránh phân mảnh RAM).
 * ======================================================================================
 */

#include <Arduino.h>
#include <BLE.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Đặt 1 để bật truyền WiFi/MQTT (hoặc truyền -DENABLE_MQTT=1 khi biên dịch)
#ifndef ENABLE_MQTT
#define ENABLE_MQTT 1
#endif

// Tắt echo ACK mặc định để giảm một nửa lưu lượng Wi-Fi trên chung anten với BLE
#ifndef ENABLE_RTT_ACK
#define ENABLE_RTT_ACK 0
#endif

#if ENABLE_MQTT
#include <WiFi.h>
#include <PubSubClient.h>
#include <esp_coexist.h>
#if __has_include("secrets.h")
#include "secrets.h"
#endif
#ifndef WIFI_SSID_LOCAL
#define WIFI_SSID_LOCAL     "YOUR_WIFI_SSID"
#endif
#ifndef WIFI_PASSWORD_LOCAL
#define WIFI_PASSWORD_LOCAL "YOUR_WIFI_PASSWORD"
#endif
#ifndef MQTT_BROKER_LOCAL
#define MQTT_BROKER_LOCAL   "192.168.1.100"
#endif
const char* WIFI_SSID      = WIFI_SSID_LOCAL;
const char* WIFI_PASSWORD  = WIFI_PASSWORD_LOCAL;
const char* MQTT_BROKER    = MQTT_BROKER_LOCAL;  // IP Wi-Fi của PC chạy Mosquitto
const int   MQTT_PORT      = 1883;
const char* MQTT_TOPIC     = "ips/tag/rssi";
const char* MQTT_ACK_TOPIC = "ips/tag/ack";
WiFiClient espClient;
PubSubClient mqttClient(espClient);
unsigned long lastReconnectAttempt = 0;
#endif

// ==========================================
// 1. CẤU HÌNH NHẬN DIỆN & THỐNG KÊ ON-CHIP
// ==========================================
#define TAG_ID              "TAG_S3"
#define NUM_ANCHORS         3       // Số Anchor (3 = A1..A3, tăng lên 4 nếu thêm A4)
#define TARGET_MAJOR        10001
#define WINDOW_MS           400     // Cửa sổ gom mẫu 400ms (2.5 Hz) phủ đủ 3 kênh 37/38/39
#define SCAN_DURATION_MS    300000  // Dọn cache quét BLE mỗi 5 phút (tránh ngắt quét mỗi 30s)
#define MAX_SAMPLES_PER_WIN 24      // Tối đa 24 mẫu/Anchor/cửa sổ (~72 bytes RAM tĩnh)
#define PAYLOAD_BUF_SIZE    512

// ==========================================
// 2. BIẾN TOÀN CỤC & ĐỒNG BỘ ĐA LUỒNG
// ==========================================
portMUX_TYPE rssiMux = portMUX_INITIALIZER_UNLOCKED;

volatile int8_t rssiSamples[NUM_ANCHORS][MAX_SAMPLES_PER_WIN];
volatile uint8_t rssiBufCount[NUM_ANCHORS];
volatile uint16_t rssiTotalCount[NUM_ANCHORS];
volatile bool scanFinished = false;

uint32_t seqNum = 0;
unsigned long windowStart = 0;

#if ENABLE_MQTT && ENABLE_RTT_ACK
long     lastRttMs = -1;
uint32_t lastRttSeq = 0;
#endif

// ==========================================
// 3. TIỆN ÍCH THỐNG KÊ & FORMAT JSON TĨNH
// ==========================================
static void insertionSortInt8(int8_t *arr, int n) {
    for (int i = 1; i < n; i++) {
        int8_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

static bool appendFmt(char *buf, size_t bufSize, size_t &pos, const char *fmt, ...) {
    if (pos >= bufSize) {
        return false;
    }
    va_list args;
    va_start(args, fmt);
    int written = vsnprintf(buf + pos, bufSize - pos, fmt, args);
    va_end(args);
    if (written < 0) {
        return false;
    }
    if ((size_t)written >= (bufSize - pos)) {
        pos = bufSize - 1;
        return false;
    }
    pos += (size_t)written;
    return true;
}

static void appendAnchorFloatMap(char *buf, size_t bufSize, size_t &pos,
                                 const char *key, const float *vals, const uint8_t *cnts) {
    appendFmt(buf, bufSize, pos, "\"%s\":{", key);
    for (int i = 0; i < NUM_ANCHORS; i++) {
        if (i > 0) appendFmt(buf, bufSize, pos, ",");
        if (cnts[i] > 0) {
            appendFmt(buf, bufSize, pos, "\"A%d\":%.1f", i + 1, vals[i]);
        } else {
            appendFmt(buf, bufSize, pos, "\"A%d\":null", i + 1);
        }
    }
    appendFmt(buf, bufSize, pos, "}");
}

// ==========================================
// 4. CALLBACK QUÉT BLE iBEACON
// ==========================================
static void onDeviceFound(const BLEAdvertisedDevice &dev) {
    if (!dev.haveManufacturerData()) {
        return;
    }

    size_t mfgLen = 0;
    const uint8_t *mfgData = dev.getManufacturerData(&mfgLen);
    if (!mfgData || mfgLen < 25) {
        return;
    }

    // Kiểm tra Apple iBeacon (Company ID 0x004C, Type/Len 0x02 0x15)
    uint16_t companyId = (uint16_t)mfgData[0] | ((uint16_t)mfgData[1] << 8);
    if (companyId != 0x004C || mfgData[2] != 0x02 || mfgData[3] != 0x15) {
        return;
    }

    BLEBeacon beacon;
    beacon.setFromPayload(mfgData, mfgLen);
    if (beacon.getMajor() != TARGET_MAJOR) {
        return;
    }

    uint16_t minor = beacon.getMinor();
    if (minor >= 1 && minor <= NUM_ANCHORS) {
        int idx = (int)minor - 1;
        int rssi = dev.getRSSI();
        if (rssi < -10 && rssi > -115) {
            portENTER_CRITICAL(&rssiMux);
            uint8_t cur = rssiBufCount[idx];
            if (cur < MAX_SAMPLES_PER_WIN) {
                rssiSamples[idx][cur] = (int8_t)rssi;
                rssiBufCount[idx] = cur + 1;
            }
            rssiTotalCount[idx]++;
            portEXIT_CRITICAL(&rssiMux);
        }
    }
}

static void onScanComplete(BLEScan::Results &) {
    scanFinished = true;
}

// ==========================================
// 5. KẾT NỐI WI-FI & MQTT (KHÔNG CHẶN BLE)
// ==========================================
#if ENABLE_MQTT
#if ENABLE_RTT_ACK
static bool extractUnsignedField(const char *jsonStr, const char *key, uint32_t &outVal) {
    const char *keyPtr = strstr(jsonStr, key);
    if (!keyPtr) return false;
    const char *colonPtr = strchr(keyPtr, ':');
    if (!colonPtr) return false;

    const char *startPtr = colonPtr + 1;
    while (*startPtr == ' ' || *startPtr == '\t') startPtr++;
    if (*startPtr < '0' || *startPtr > '9') return false;

    outVal = strtoul(startPtr, nullptr, 10);
    return true;
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
    if (strcmp(topic, MQTT_ACK_TOPIC) != 0) {
        return;
    }
    char msg[128];
    unsigned int copyLen = (length < sizeof(msg) - 1) ? length : (sizeof(msg) - 1);
    memcpy(msg, payload, copyLen);
    msg[copyLen] = '\0';

    uint32_t echoedTs = 0;
    uint32_t echoedSeq = 0;
    if (extractUnsignedField(msg, "\"ts\"", echoedTs)) {
        unsigned long nowMs = millis();
        if (nowMs >= echoedTs) {
            lastRttMs = (long)(nowMs - echoedTs);
            if (extractUnsignedField(msg, "\"seq\"", echoedSeq)) {
                lastRttSeq = echoedSeq;
            }
        }
    }
}
#endif

void connectWiFiInitial() {
    Serial.printf("\n[WiFi] Đang kết nối tới %s...", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(WIFI_PS_MIN_MODEM); // Bắt buộc bật modem-sleep khi chạy chung WiFi + BLE
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    unsigned long startAttempt = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - startAttempt < 12000) {
        delay(250);
        Serial.print(".");
    }
    if (WiFi.status() == WL_CONNECTED) {
        Serial.printf("\n[WiFi] Đã kết nối! IP: %s\n", WiFi.localIP().toString().c_str());
    } else {
        Serial.println("\n[WiFi] Quá hạn kết nối ban đầu, sẽ thử lại trong loop.");
    }
}

void checkWiFiAndMQTT() {
    unsigned long now = millis();
    if (WiFi.status() != WL_CONNECTED) {
        if (now - lastReconnectAttempt >= 5000) {
            lastReconnectAttempt = now;
            WiFi.disconnect(false);
            WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        }
        return;
    }
    if (!mqttClient.connected()) {
        if (now - lastReconnectAttempt >= 4000) {
            lastReconnectAttempt = now;
            if (mqttClient.connect("ESP32S3_IPS_Tag")) {
#if ENABLE_RTT_ACK
                mqttClient.subscribe(MQTT_ACK_TOPIC);
                Serial.printf("[MQTT] Đã kết nối Broker & lắng nghe ACK tại %s\n", MQTT_ACK_TOPIC);
#else
                Serial.printf("[MQTT] Đã kết nối Broker %s:%d (chế độ 1 chiều tối ưu BLE)\n",
                              MQTT_BROKER, MQTT_PORT);
#endif
            }
        }
    }
}
#endif

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("\n==========================================================");
    Serial.println("  ESP32-S3 BLE TAG RECEIVER — ON-CHIP MED/MAX/IQR (400ms) ");
    Serial.println("==========================================================");

    for (int i = 0; i < NUM_ANCHORS; i++) {
        rssiBufCount[i] = 0;
        rssiTotalCount[i] = 0;
    }

#if ENABLE_MQTT
    connectWiFiInitial();
    mqttClient.setSocketTimeout(2);
    mqttClient.setBufferSize(PAYLOAD_BUF_SIZE);
    mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
#if ENABLE_RTT_ACK
    mqttClient.setCallback(onMqttMessage);
#endif
#endif

    BTStatus bleStatus = BLE.begin("IPS_TAG_S3");
    if (!bleStatus) {
        Serial.printf("[LỖI] BLE.begin thất bại: %s\n", bleStatus.toString());
        while (true) {
            delay(1000);
        }
    }

#if ENABLE_MQTT
    // Ưu tiên anten cho BLE Scan vì Wi-Fi chỉ đẩy 1 gói JSON nhỏ mỗi 400ms (không nhận ACK)
    esp_coex_preference_set(ESP_COEX_PREFER_BT);
#endif

    BLEScan scan = BLE.getScan();
    scan.setActiveScan(false);
    scan.setInterval(50);
    scan.setWindow(ENABLE_MQTT ? 42 : 50);
    scan.setFilterDuplicates(false);
    scan.onResult(onDeviceFound);
    scan.onComplete(onScanComplete);

    scan.start(SCAN_DURATION_MS, false);
    windowStart = millis();
    Serial.printf("[BLE] Đang quét %d Anchor (Major=%u, Minor=1..%d) | Window=%dms (%.1fHz) | Scan=%lus | Coex=PREFER_BT\n",
                  NUM_ANCHORS, TARGET_MAJOR, NUM_ANCHORS,
                  WINDOW_MS, 1000.0f / (float)WINDOW_MS,
                  (unsigned long)(SCAN_DURATION_MS / 1000));
}

void loop() {
#if ENABLE_MQTT
    checkWiFiAndMQTT();
    if (mqttClient.connected()) {
        mqttClient.loop();
    }
#endif

    if (scanFinished) {
        scanFinished = false;
        BLEScan scan = BLE.getScan();
        scan.clearResults();
        scan.start(SCAN_DURATION_MS, false);
    }

    unsigned long now = millis();
    if (now - windowStart >= WINDOW_MS) {
        int8_t   localSamples[NUM_ANCHORS][MAX_SAMPLES_PER_WIN];
        uint8_t  bufCntCopy[NUM_ANCHORS];
        uint16_t totCntCopy[NUM_ANCHORS];

        portENTER_CRITICAL(&rssiMux);
        for (int i = 0; i < NUM_ANCHORS; i++) {
            uint8_t n = rssiBufCount[i];
            if (n > MAX_SAMPLES_PER_WIN) n = MAX_SAMPLES_PER_WIN;
            bufCntCopy[i] = n;
            totCntCopy[i] = rssiTotalCount[i];
            for (uint8_t j = 0; j < n; j++) {
                localSamples[i][j] = rssiSamples[i][j];
            }
            rssiBufCount[i] = 0;
            rssiTotalCount[i] = 0;
        }
        portEXIT_CRITICAL(&rssiMux);

        // Giữ nhịp 400ms đều đặn, tự đồng bộ lại nếu trễ quá 2 chu kỳ
        if (now - windowStart >= (unsigned long)(2 * WINDOW_MS)) {
            windowStart = now;
        } else {
            windowStart += WINDOW_MS;
        }
        seqNum++;

        float medVals[NUM_ANCHORS];
        float maxVals[NUM_ANCHORS];
        float iqrVals[NUM_ANCHORS];

        for (int i = 0; i < NUM_ANCHORS; i++) {
            int n = (int)bufCntCopy[i];
            if (n > 0) {
                insertionSortInt8(localSamples[i], n);
                if (n & 1) {
                    medVals[i] = (float)localSamples[i][n / 2];
                } else {
                    medVals[i] = 0.5f * ((float)localSamples[i][n / 2 - 1] + (float)localSamples[i][n / 2]);
                }
                maxVals[i] = (float)localSamples[i][n - 1];
                int p25 = (int)localSamples[i][n / 4];
                int p75 = (int)localSamples[i][(3 * (n - 1)) / 4];
                iqrVals[i] = (float)(p75 - p25);
            } else {
                medVals[i] = 0.0f;
                maxVals[i] = 0.0f;
                iqrVals[i] = 0.0f;
            }
        }

        static char payload[PAYLOAD_BUF_SIZE];
        size_t pos = 0;
        payload[0] = '\0';

        appendFmt(payload, sizeof(payload), pos, "{\"tag_id\":\"%s\",\"seq\":%lu,", TAG_ID, (unsigned long)seqNum);
        appendAnchorFloatMap(payload, sizeof(payload), pos, "rssi", medVals, bufCntCopy);
        appendFmt(payload, sizeof(payload), pos, ",");
        appendAnchorFloatMap(payload, sizeof(payload), pos, "rssi_max", maxVals, bufCntCopy);
        appendFmt(payload, sizeof(payload), pos, ",");
        appendAnchorFloatMap(payload, sizeof(payload), pos, "rssi_iqr", iqrVals, bufCntCopy);
        appendFmt(payload, sizeof(payload), pos, ",\"vector\":[");
        for (int i = 0; i < NUM_ANCHORS; i++) {
            if (i > 0) appendFmt(payload, sizeof(payload), pos, ",");
            if (bufCntCopy[i] > 0) {
                appendFmt(payload, sizeof(payload), pos, "%.1f", medVals[i]);
            } else {
                appendFmt(payload, sizeof(payload), pos, "null");
            }
        }
        appendFmt(payload, sizeof(payload), pos, "],\"counts\":{");
        for (int i = 0; i < NUM_ANCHORS; i++) {
            if (i > 0) appendFmt(payload, sizeof(payload), pos, ",");
            appendFmt(payload, sizeof(payload), pos, "\"A%d\":%u", i + 1, (unsigned int)totCntCopy[i]);
        }
#if ENABLE_MQTT && ENABLE_RTT_ACK
        long rttReport = lastRttMs;
        uint32_t rttSeqReport = lastRttSeq;
        lastRttMs = -1;
        appendFmt(payload, sizeof(payload), pos, "},\"last_rtt_ms\":%ld,\"last_rtt_seq\":%lu,\"ts\":%lu}",
                  rttReport, (unsigned long)rttSeqReport, now);
#else
        appendFmt(payload, sizeof(payload), pos, "},\"ts\":%lu}", now);
#endif

        Serial.println(payload);

#if ENABLE_MQTT
        if (mqttClient.connected()) {
            mqttClient.publish(MQTT_TOPIC, payload);
        }
#endif
    }

    delay(2);
}
