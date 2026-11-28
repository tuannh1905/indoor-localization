/*
 * ======================================================================================
 * MODULE PHÁT BLE (TRANSMITTER / TAG) - DÀNH CHO ESP32 BẢN THƯỜNG (ESP-WROOM-32 / DevKit V1)
 * Tương thích: ESP32 Arduino Core v4.0.0 (#include <BLE.h>)
 * ======================================================================================
 * MỤC ĐÍCH KIỂM THỬ PHẦN CỨNG:
 * 1. Đẩy công suất phát vô tuyến RF lên mức CỰC ĐẠI (+9 dBm) để kiểm tra độ nhạy và tầm xa.
 * 2. Phát liên tục gói tin BLE iBeacon với chu kỳ 100ms (10 gói/giây).
 * 3. Chớp đèn LED Onboard (GPIO 2) báo hiệu trạng thái phát sóng.
 * 4. In thông tin chẩn đoán phần cứng (MAC, Tx Power, Uptime, Heap RAM) ra Serial Monitor.
 * ======================================================================================
 */

#include <Arduino.h>
#include <BLE.h>

// ======================================================================================
// 1. CẤU HÌNH THÔNG SỐ VÔ TUYẾN & IBEACON
// ======================================================================================
#define DEVICE_NAME       "ESP32_TX_TEST"
#define MAJOR_VAL         10001
#define MINOR_VAL         19999
#define MEASURED_POWER_1M -56
#define LED_PIN           2

static const BLEUUID PROXIMITY_UUID("fda50693-a4e2-4fb1-afc0-c6fe071bfcd0");

unsigned long lastHeartbeat = 0;
unsigned long txSeconds = 0;

void setup() {
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Serial.begin(115200);
    delay(1000);

    Serial.println("\n");
    Serial.println("===============================================================");
    Serial.println("      ESP32 BLE TRANSMITTER (TEST PHẦN CỨNG THU PHÁT)         ");
    Serial.println("===============================================================");
    Serial.println("[CHIP] Nền tảng: ESP32 Tiêu chuẩn (Core v4.0.0)");

    // 1. Khởi tạo BLE
    BTStatus status = BLE.begin(DEVICE_NAME);
    if (!status) {
        Serial.printf("[LỖI] BLE.begin thất bại: %s\n", status.toString());
        while (true) {
            delay(1000);
        }
    }

    // 2. Công suất phát cực đại (+9 dBm)
    BLE.setPower(9);
    Serial.printf("[RF-PA] -> Cấu hình công suất phát: +%d dBm\n", BLE.getPower());

    // 3. Đóng gói iBeacon
    BLEBeacon beacon;
    beacon.setManufacturerId(0x004C);
    beacon.setProximityUUID(PROXIMITY_UUID);
    beacon.setMajor(MAJOR_VAL);
    beacon.setMinor(MINOR_VAL);
    beacon.setSignalPower(MEASURED_POWER_1M);

    BLEAdvertising adv = BLE.getAdvertising();
    BLEAdvertisementData advData = beacon.getAdvertisementData();
    advData.setFlags(BLEAdvFlag::GeneralDisc | BLEAdvFlag::BrEdrNotSupported);

    BLEAdvertisementData scanResp;
    scanResp.setName(DEVICE_NAME);

    adv.setAdvertisementData(advData);
    adv.setScanResponseData(scanResp);
    adv.setInterval(100, 100); // 100 ms
    adv.setType(BLEAdvType::ScannableUndirected);

    BTStatus advStatus = adv.start();
    if (!advStatus) {
        Serial.printf("[LỖI] adv.start thất bại: %s\n", advStatus.toString());
    } else {
        Serial.println("[STATUS] -> BLE Advertising ĐÃ BẮT ĐẦU!");
        Serial.printf("[INFO]   MAC Address  : %s\n", BLE.getAddress().toString().c_str());
        Serial.printf("[INFO]   Tên thiết bị : %s\n", DEVICE_NAME);
        Serial.printf("[INFO]   Chu kỳ phát  : 100 ms (~10 gói/giây)\n");
        Serial.printf("[INFO]   Beacon UUID  : %s\n", PROXIMITY_UUID.toString().c_str());
        Serial.printf("[INFO]   Major / Minor: %u / %u\n", MAJOR_VAL, MINOR_VAL);
        Serial.println("===============================================================\n");
    }

    for (int i = 0; i < 3; i++) {
        digitalWrite(LED_PIN, HIGH);
        delay(100);
        digitalWrite(LED_PIN, LOW);
        delay(100);
    }
}

void loop() {
    digitalWrite(LED_PIN, HIGH);
    delay(50);
    digitalWrite(LED_PIN, LOW);

    if (millis() - lastHeartbeat >= 2000) {
        lastHeartbeat = millis();
        txSeconds += 2;
        Serial.printf("[HEARTBEAT] Đang phát ổn định | Uptime: %lu s | Tx Power: +%d dBm | Free RAM: %u bytes\n",
                      txSeconds, BLE.getPower(), ESP.getFreeHeap());
    }

    delay(950);
}
