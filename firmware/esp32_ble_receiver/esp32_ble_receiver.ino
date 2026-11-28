/*
 * ======================================================================================
 * MODULE THU & CHẨN ĐOÁN BLE + ĐO PHƯƠNG SAI NHIỄU THỰC TẾ (RECEIVER / DIAGNOSTIC STATION)
 * Tương thích: ESP32 Arduino Core v4.0.0 (#include <BLE.h>)
 * ======================================================================================
 * MỤC ĐÍCH KIỂM THỬ PHẦN CỨNG & CALIBRATE NHIỄU:
 * 1. Quét liên tục sóng BLE với 100% Duty Cycle (Window = Interval = 100ms).
 * 2. Bắt gói tin iBeacon từ Node Phát (Major 10001 / Minor 19999 hoặc ESP32_TX_TEST / IPS_TAG_S3).
 * 3. Thu thập dữ liệu RSSI thô (không dùng Kalman) để đo đạc chính xác:
 *    - Mean RSSI (dùng xác định RSSI_AT_1M tại khoảng cách 1m)
 *    - Độ lệch chuẩn (Sigma) & Phương sai nhiễu R = Sigma^2 (dBm^2)
 *    - Biên độ dao động đỉnh-đỉnh (Jitter = Max - Min)
 *    - Khoảng cách ước lượng Log-distance dựa trên Mean RSSI
 *    - Tần suất gói tin & Tỷ lệ rớt gói (Packet Loss Rate %)
 * ======================================================================================
 */

#include <Arduino.h>
#include <BLE.h>
#include <math.h>

// ======================================================================================
// 1. CẤU HÌNH NHẬN DIỆN THIẾT BỊ PHÁT & MÔ HÌNH SUY HAO
// ======================================================================================
#define TARGET_NAME         "ESP32_TX_TEST"
#define TARGET_TAG_NAME     "IPS_TAG_S3"
#define TARGET_MAJOR        10001
#define TARGET_MINOR        19999

#define RSSI_AT_1M          -56.0f
#define PATH_LOSS_EXPONENT  2.6f

#define LED_PIN             2
#define STATS_WINDOW        50

// ======================================================================================
// 2. BIẾN TOÀN CỤC & BỘ ĐỆM THỐNG KÊ
// ======================================================================================
portMUX_TYPE statsMux = portMUX_INITIALIZER_UNLOCKED;

float rssiHistory[STATS_WINDOW];
int historyIndex = 0;
int historyCount = 0;

unsigned long totalPacketsReceived = 0;
unsigned long lastPacketTime = 0;
unsigned long testStartTime = 0;
unsigned long lastDashboardPrint = 0;

int latestRawRSSI = 0;
unsigned long latestDeltaMs = 0;

float calculateDistance(float rssi) {
    if (rssi == 0.0f) return -1.0f;
    float ratio = (RSSI_AT_1M - rssi) / (10.0f * PATH_LOSS_EXPONENT);
    return powf(10.0f, ratio);
}

// ======================================================================================
// 3. CALLBACK XỬ LÝ KHI BẮT ĐƯỢC GÓI TIN BLE (CORE v4.0.0)
// ======================================================================================
static void onDeviceFound(const BLEAdvertisedDevice &dev) {
    bool isTarget = false;

    // 1. Kiểm tra theo cấu trúc Apple iBeacon (0x004C, header 0x02 0x15)
    if (dev.haveManufacturerData()) {
        size_t mfgLen = 0;
        const uint8_t *mfgData = dev.getManufacturerData(&mfgLen);
        if (mfgData && mfgLen >= 25) {
            uint16_t companyId = (uint16_t)mfgData[0] | ((uint16_t)mfgData[1] << 8);
            if (companyId == 0x004C && mfgData[2] == 0x02 && mfgData[3] == 0x15) {
                BLEBeacon beacon;
                beacon.setFromPayload(mfgData, mfgLen);
                if (beacon.getMajor() == TARGET_MAJOR && beacon.getMinor() == TARGET_MINOR) {
                    isTarget = true;
                }
            }
        }
    }

    // 2. Dự phòng kiểm tra theo tên thiết bị
    if (!isTarget && dev.haveName()) {
        String devName = dev.getName();
        if (devName == TARGET_NAME || devName == TARGET_TAG_NAME) {
            isTarget = true;
        }
    }

    if (isTarget) {
        unsigned long now = millis();
        int rssi = dev.getRSSI();

        portENTER_CRITICAL(&statsMux);
        latestDeltaMs = (lastPacketTime > 0) ? (now - lastPacketTime) : 100;
        lastPacketTime = now;
        latestRawRSSI = rssi;

        rssiHistory[historyIndex] = (float)rssi;
        historyIndex = (historyIndex + 1) % STATS_WINDOW;
        if (historyCount < STATS_WINDOW) {
            historyCount++;
        }
        totalPacketsReceived++;
        portEXIT_CRITICAL(&statsMux);

        digitalWrite(LED_PIN, HIGH);
    }
}

// ======================================================================================
// 4. IN BẢNG CHẨN ĐOÁN PHẦN CỨNG & PHƯƠNG SAI NHIỄU THỰC TẾ
// ======================================================================================
void printDiagnosticDashboard() {
    float bufCopy[STATS_WINDOW];
    int countCopy = 0;
    int rawCopy = 0;
    unsigned long deltaCopy = 0;
    unsigned long totalCopy = 0;

    portENTER_CRITICAL(&statsMux);
    countCopy = historyCount;
    rawCopy = latestRawRSSI;
    deltaCopy = latestDeltaMs;
    totalCopy = totalPacketsReceived;
    for (int i = 0; i < countCopy; i++) {
        bufCopy[i] = rssiHistory[i];
    }
    portEXIT_CRITICAL(&statsMux);

    if (countCopy == 0) {
        Serial.println("[WAITING] Đang tìm kiếm Node Phát... (Kiểm tra nguồn và khoảng cách Node Phát)");
        return;
    }

    float sum = 0.0f;
    float minRSSI = 999.0f;
    float maxRSSI = -999.0f;

    for (int i = 0; i < countCopy; i++) {
        float val = bufCopy[i];
        sum += val;
        if (val < minRSSI) minRSSI = val;
        if (val > maxRSSI) maxRSSI = val;
    }

    float meanRSSI = sum / (float)countCopy;
    float jitter = maxRSSI - minRSSI;

    float sqDiffSum = 0.0f;
    for (int i = 0; i < countCopy; i++) {
        float diff = bufCopy[i] - meanRSSI;
        sqDiffSum += diff * diff;
    }
    float varianceR = (countCopy > 1) ? (sqDiffSum / (float)(countCopy - 1)) : 0.0f;
    float stdDev = sqrtf(varianceR);
    float estDistance = calculateDistance(meanRSSI);

    unsigned long elapsedSec = (millis() - testStartTime) / 1000;
    if (elapsedSec == 0) elapsedSec = 1;
    unsigned long expectedPackets = elapsedSec * 10;
    float packetDeliveryRate = (float)totalCopy / (float)expectedPackets * 100.0f;
    if (packetDeliveryRate > 100.0f) packetDeliveryRate = 100.0f;
    float packetLossRate = 100.0f - packetDeliveryRate;

    int barLen = map(constrain((int)meanRSSI, -95, -40), -95, -40, 1, 20);
    String signalBar = "[";
    for (int i = 0; i < 20; i++) {
        signalBar += (i < barLen) ? "=" : " ";
    }
    signalBar += "]";

    String hwHealth = "TỐT (ỔN ĐỊNH)";
    if (jitter > 18.0f || stdDev > 5.0f) {
        hwHealth = "NHIỄU CAO (Kiểm tra nguồn USB / Ăng-ten / Vật cản)";
    } else if (packetLossRate > 25.0f) {
        hwHealth = "RỚT GÓI NHIỀU (Kiểm tra cự ly / Nhiễu 2.4GHz)";
    }

    Serial.println("\n==========================================================================");
    Serial.printf("   CHẨN ĐOÁN RF BLE & ĐO PHƯƠNG SAI NHIỄU THỰC TẾ (Uptime: %lu s)\n", elapsedSec);
    Serial.println("==========================================================================");
    Serial.printf(" [TÍN HIỆU THÔ]      RSSI Mới nhất: %3d dBm  |  Mean (%d mẫu): %5.2f dBm\n",
                  rawCopy, countCopy, meanRSSI);
    Serial.printf(" [THANH SÓNG RF]     %s  Khoảng cách (theo Mean): ~%4.2f m\n",
                  signalBar.c_str(), estDistance);
    Serial.printf(" [CHU KỲ GÓI TIN]    Khoảng cách 2 gói: %3lu ms (Kỳ vọng: 100 ms)\n", deltaCopy);
    Serial.println("--------------------------------------------------------------------------");
    Serial.printf(" [BIÊN ĐỘ]           Min: %3.0f dBm | Max: %3.0f dBm | Jitter (P-to-P): %4.1f dBm\n",
                  minRSSI, maxRSSI, jitter);
    Serial.printf(" [THÔNG SỐ NHIỄU]    Độ lệch chuẩn (Sigma): %5.2f dBm | Phương sai (R = s^2): %6.2f dBm^2\n",
                  stdDev, varianceR);
    Serial.printf(" [GÓI TIN & MẠNG]    Đã nhận: %lu gói  |  Tỷ lệ nhận: %4.1f%%  |  Rớt gói: %4.1f%%\n",
                  totalCopy, packetDeliveryRate, packetLossRate);
    Serial.printf(" [ĐÁNH GIÁ PHẦN CỨNG] => %s\n", hwHealth.c_str());
    Serial.println("==========================================================================");
}

void setup() {
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Serial.begin(115200);
    delay(1000);

    Serial.println("\n");
    Serial.println("===============================================================");
    Serial.println("      ESP32 BLE RECEIVER & NOISE VARIANCE DIAGNOSTIC           ");
    Serial.println("===============================================================");
    Serial.println("[CẤU HÌNH QUÉT] 100% Duty Cycle (Window = 100ms, Interval = 100ms)");
    Serial.printf("[MỤC TIÊU BẮT]  Major: %u | Minor: %u (hoặc %s / %s)\n",
                  TARGET_MAJOR, TARGET_MINOR, TARGET_NAME, TARGET_TAG_NAME);
    Serial.println("---------------------------------------------------------------");

    BTStatus status = BLE.begin("ESP32_RX_TEST");
    if (!status) {
        Serial.printf("[LỖI] BLE.begin thất bại: %s\n", status.toString());
        while (true) {
            delay(1000);
        }
    }

    BLEScan scan = BLE.getScan();
    scan.setActiveScan(false);
    scan.setInterval(100); // 100 ms
    scan.setWindow(100);   // 100 ms -> 100% Duty cycle
    scan.setFilterDuplicates(false);
    scan.onResult(onDeviceFound);

    testStartTime = millis();
    lastDashboardPrint = millis();

    Serial.println("[STATUS] -> Bộ thu BLE đã sẵn sàng. Đang thu mẫu thô...\n");
}

void loop() {
    BLEScan scan = BLE.getScan();
    scan.startBlocking(1000); // Quét 1000 ms
    scan.clearResults();

    digitalWrite(LED_PIN, LOW);

    if (millis() - lastDashboardPrint >= 1500) {
        lastDashboardPrint = millis();
        printDiagnosticDashboard();
    }
}
