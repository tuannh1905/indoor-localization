/*
 * ======================================================================================
 * NODE ANCHOR: ESP32 DevKit V1 - PHÁT TÍN HIỆU BLE iBEACON CỐ ĐỊNH (+9 dBm, 100ms)
 * Tương thích: ESP32 Arduino Core v4.0.0 (#include <BLE.h>)
 * ======================================================================================
 * VAI TRÒ TRONG HỆ THỐNG (KIẾN TRÚC TAG THU):
 * - 3 Anchor gắn cố định tại 3 góc phòng, chỉ cần cấp nguồn để phát iBeacon liên tục.
 * - KHÔNG cần WiFi, KHÔNG cần MQTT (không cần cài thư viện PubSubClient).
 * - Đổi ANCHOR_INDEX thành 1 (A1), 2 (A2), 3 (A3) trước khi nạp cho từng mạch.
 * ======================================================================================
 */

#include <Arduino.h>
#include <BLE.h>

// ==========================================
// 1. CẤU HÌNH ĐỊNH DANH ANCHOR
// ==========================================
#define ANCHOR_INDEX      3       // 1 = A1, 2 = A2, 3 = A3 (hỗ trợ 4 = A4)
#define TARGET_MAJOR      10001
#define MEASURED_POWER_1M -56     // RSSI tham chiếu tại 1m khi phát +9 dBm
#define LED_PIN           2

static const BLEUUID PROXIMITY_UUID("fda50693-a4e2-4fb1-afc0-c6fe071bfcd0");

unsigned long lastHeartbeat = 0;

void setup() {
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Serial.begin(115200);
    delay(1000);

    String devName = String("IPS_ANCHOR_A") + ANCHOR_INDEX;
    Serial.println("\n==========================================");
    Serial.printf("  %s - BLE iBEACON TRANSMITTER\n", devName.c_str());
    Serial.println("==========================================");

    // 1. Khởi tạo BLE Stack v4.0.0
    BTStatus status = BLE.begin(devName);
    if (!status) {
        Serial.printf("[LỖI] BLE.begin thất bại: %s\n", status.toString());
        while (true) {
            delay(1000);
        }
    }

    // 2. Đặt công suất phát cực đại (+9 dBm)
    BLE.setPower(9);
    Serial.printf("[RF] Công suất phát: +%d dBm\n", BLE.getPower());

    // 3. Cấu hình gói tin Apple iBeacon (Minor = ANCHOR_INDEX để Tag phân biệt A1/A2/A3)
    BLEBeacon beacon;
    beacon.setManufacturerId(0x004C);
    beacon.setProximityUUID(PROXIMITY_UUID);
    beacon.setMajor(TARGET_MAJOR);
    beacon.setMinor(ANCHOR_INDEX);
    beacon.setSignalPower(MEASURED_POWER_1M);

    // 4. Cấu hình Advertising chu kỳ 25-35ms
    // Dùng ConnectableScannable (ADV_IND) để chip BLE 4.2 không kẹp min interval về 100ms
    BLEAdvertising adv = BLE.getAdvertising();
    BLEAdvertisementData advData = beacon.getAdvertisementData();
    advData.setFlags(BLEAdvFlag::GeneralDisc | BLEAdvFlag::BrEdrNotSupported);

    adv.setAdvertisementData(advData);
    adv.setInterval(25, 35); // ms
    adv.setType(BLEAdvType::ConnectableScannable);

    BTStatus advStatus = adv.start();
    if (!advStatus) {
        Serial.printf("[LỖI] adv.start thất bại: %s\n", advStatus.toString());
    } else {
        Serial.printf("[BLE] Đang phát iBeacon A%d (Major=%u, Minor=%u) mỗi 25-35ms...\n",
                      ANCHOR_INDEX, TARGET_MAJOR, ANCHOR_INDEX);
    }
}

void loop() {
    // Nháy LED nhẹ mỗi 2 giây báo Anchor đang phát ổn định
    if (millis() - lastHeartbeat >= 2000) {
        lastHeartbeat = millis();
        digitalWrite(LED_PIN, HIGH);
        delay(40);
        digitalWrite(LED_PIN, LOW);
        Serial.printf("[A%d] Đang phát ổn định | Uptime: %lu s | Tx: +%d dBm\n",
                      ANCHOR_INDEX, millis() / 1000, BLE.getPower());
    }
    delay(50);
}
