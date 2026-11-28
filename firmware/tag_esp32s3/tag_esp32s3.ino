/*
 * ======================================================================================
 * NODE TAG: ESP32-S3 - QUÉT & GOM MẢNG RSSI [A1, A2, A3] + ĐO ĐỘ TRỄ MQTT (RTT)
 * Tương thích: ESP32 Arduino Core v4.0.0 (#include <BLE.h>) + PubSubClient
 * ======================================================================================
 * VAI TRÒ TRONG HỆ THỐNG (KIẾN TRÚC TAG THU):
 * - Quét liên tục các Anchor phát iBeacon (Major = 10001, Minor = 1..NUM_ANCHORS).
 * - Mỗi 200ms xuất 1 vector thô dạng JSON gồm [A1, A2, A3], seq và last_rtt_ms.
 * - Tùy chọn gửi không dây qua WiFi/MQTT lên topic "ips/tag/rssi":
 *   + ENABLE_MQTT = 0 (mặc định): Nạp chạy & xem Serial ngay, chưa cần WiFi.
 *   + ENABLE_MQTT = 1: Điền WIFI_SSID, WIFI_PASSWORD, kiểm tra MQTT_BROKER rồi nạp.
 * ======================================================================================
 */

#include <Arduino.h>
#include <BLE.h>
#include <stdlib.h>

// Đặt 1 để bật truyền WiFi/MQTT (hoặc truyền -DENABLE_MQTT=1 khi biên dịch)
#ifndef ENABLE_MQTT
#define ENABLE_MQTT 1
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
const char* WIFI_SSID     = WIFI_SSID_LOCAL;
const char* WIFI_PASSWORD = WIFI_PASSWORD_LOCAL;
const char* MQTT_BROKER   = MQTT_BROKER_LOCAL;  // IP Wi-Fi của PC chạy Mosquitto
const int   MQTT_PORT     = 1883;
const char* MQTT_TOPIC     = "ips/tag/rssi";
const char* MQTT_ACK_TOPIC = "ips/tag/ack";
WiFiClient espClient;
PubSubClient mqttClient(espClient);
unsigned long lastReconnectAttempt = 0;
#endif

// ==========================================
// 1. CẤU HÌNH NHẬN DIỆN CÁC ANCHOR
// ==========================================
#define TAG_ID           "TAG_S3"
#define NUM_ANCHORS      3       // Số Anchor (3 = A1..A3, tăng lên 4 nếu thêm A4)
#define TARGET_MAJOR     10001
#define WINDOW_MS        200     // Chu kỳ xuất vector [A1, A2, A3] (200ms = 5Hz)
#define SCAN_DURATION_MS 30000   // Dọn cache quét BLE mỗi 30 giây để giảm ngắt quét

// ==========================================
// 2. BIẾN TOÀN CỤC & ĐỒNG BỘ ĐA LUỒNG
// ==========================================
portMUX_TYPE rssiMux = portMUX_INITIALIZER_UNLOCKED;

volatile long rssiSum[NUM_ANCHORS];
volatile int  rssiCount[NUM_ANCHORS];
volatile bool scanFinished = false;

uint32_t seqNum = 0;
long     lastRttMs = -1;
uint32_t lastRttSeq = 0;

unsigned long windowStart = 0;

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

        portENTER_CRITICAL(&rssiMux);
        rssiSum[idx] += rssi;
        rssiCount[idx]++;
        portEXIT_CRITICAL(&rssiMux);
    }
}

static void onScanComplete(BLEScan::Results &) {
    scanFinished = true;
}

#if ENABLE_MQTT
static bool extractUnsignedField(const String &jsonStr, const char *key, uint32_t &outVal) {
    int keyIdx = jsonStr.indexOf(key);
    if (keyIdx < 0) return false;
    int colonIdx = jsonStr.indexOf(':', keyIdx);
    if (colonIdx < 0) return false;

    const char *startPtr = jsonStr.c_str() + colonIdx + 1;
    while (*startPtr == ' ' || *startPtr == '\t') startPtr++;
    if (*startPtr < '0' || *startPtr > '9') return false;

    outVal = strtoul(startPtr, nullptr, 10);
    return true;
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
    if (strcmp(topic, MQTT_ACK_TOPIC) != 0) {
        return;
    }

    String msg;
    msg.reserve(length + 1);
    for (unsigned int i = 0; i < length; i++) {
        msg += (char)payload[i];
    }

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

void connectWiFiInitial() {
    Serial.printf("\n[WiFi] Đang kết nối tới %s...", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(WIFI_PS_MIN_MODEM); // Bắt buộc bật modem-sleep khi chạy chung WiFi + BLE
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    unsigned long startAttempt = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - startAttempt < 15000) {
        delay(300);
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
        if (now - lastReconnectAttempt >= 3000) {
            lastReconnectAttempt = now;
            WiFi.disconnect(false);
            WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        }
        return;
    }
    if (!mqttClient.connected()) {
        if (now - lastReconnectAttempt >= 3000) {
            lastReconnectAttempt = now;
            if (mqttClient.connect("ESP32S3_IPS_Tag")) {
                mqttClient.subscribe(MQTT_ACK_TOPIC);
                Serial.printf("[MQTT] Đã kết nối Broker & lắng nghe ACK tại %s\n", MQTT_ACK_TOPIC);
            }
        }
    }
}
#endif

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("\n==================================================");
    Serial.println("  ESP32-S3 BLE TAG RECEIVER - MẢNG [A1, A2, A3]   ");
    Serial.println("==================================================");

    for (int i = 0; i < NUM_ANCHORS; i++) {
        rssiSum[i] = 0;
        rssiCount[i] = 0;
    }

#if ENABLE_MQTT
    connectWiFiInitial();
    mqttClient.setBufferSize(512);
    mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
    mqttClient.setCallback(onMqttMessage);
#endif

    BTStatus bleStatus = BLE.begin("IPS_TAG_S3");
    if (!bleStatus) {
        Serial.printf("[LỖI] BLE.begin thất bại: %s\n", bleStatus.toString());
        while (true) {
            delay(1000);
        }
    }

#if ENABLE_MQTT
    esp_coex_preference_set(ESP_COEX_PREFER_BALANCE); // Cân bằng khe anten giữa WiFi/MQTT và BLE Scan
#endif

    BLEScan scan = BLE.getScan();
    scan.setActiveScan(false);
    scan.setInterval(50);
    scan.setWindow(ENABLE_MQTT ? 35 : 50);
    scan.setFilterDuplicates(false);
    scan.onResult(onDeviceFound);
    scan.onComplete(onScanComplete);

    scan.start(SCAN_DURATION_MS, false);
    windowStart = millis();
    Serial.printf("[BLE] Đang quét %d Anchor (Major=%u, Minor=1..%d), chu kỳ %dms...\n",
                  NUM_ANCHORS, TARGET_MAJOR, NUM_ANCHORS, WINDOW_MS);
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
        long sumCopy[NUM_ANCHORS];
        int  cntCopy[NUM_ANCHORS];

        portENTER_CRITICAL(&rssiMux);
        for (int i = 0; i < NUM_ANCHORS; i++) {
            sumCopy[i] = rssiSum[i];
            cntCopy[i] = rssiCount[i];
            rssiSum[i] = 0;
            rssiCount[i] = 0;
        }
        portEXIT_CRITICAL(&rssiMux);

        windowStart = now;
        seqNum++;

        long rttReport = lastRttMs;
        uint32_t rttSeqReport = lastRttSeq;
        lastRttMs = -1; // Chỉ báo mỗi mẫu RTT 1 lần để Server không đếm trùng

        String payload = "{\"tag_id\":\"";
        payload += TAG_ID;
        payload += "\",\"seq\":";
        payload += seqNum;
        payload += ",\"rssi\":{";
        for (int i = 0; i < NUM_ANCHORS; i++) {
            if (i > 0) payload += ",";
            payload += "\"A";
            payload += (i + 1);
            payload += "\":";
            if (cntCopy[i] > 0) {
                float avg = (float)sumCopy[i] / (float)cntCopy[i];
                payload += String(avg, 1);
            } else {
                payload += "null";
            }
        }
        payload += "},\"vector\":[";
        for (int i = 0; i < NUM_ANCHORS; i++) {
            if (i > 0) payload += ",";
            if (cntCopy[i] > 0) {
                float avg = (float)sumCopy[i] / (float)cntCopy[i];
                payload += String(avg, 1);
            } else {
                payload += "null";
            }
        }
        payload += "],\"counts\":{";
        for (int i = 0; i < NUM_ANCHORS; i++) {
            if (i > 0) payload += ",";
            payload += "\"A";
            payload += (i + 1);
            payload += "\":";
            payload += cntCopy[i];
        }
        payload += "},\"last_rtt_ms\":";
        payload += rttReport;
        payload += ",\"last_rtt_seq\":";
        payload += rttSeqReport;
        payload += ",\"ts\":";
        payload += now;
        payload += "}";

        Serial.println(payload);

#if ENABLE_MQTT
        if (mqttClient.connected()) {
            mqttClient.publish(MQTT_TOPIC, payload.c_str());
        }
#endif
    }

    delay(2);
}
