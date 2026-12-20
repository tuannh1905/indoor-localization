/*
 * ======================================================================================
 * NODE ANCHOR: ESP32 DevKit V1 - PHÁT TÍN HIỆU BLE iBEACON TỐI ƯU PHÒNG NHỎ (+3 dBm)
 * Tương thích: ESP32 Arduino Core v4.0.0 (#include <BLE.h>)
 * ======================================================================================
 * NÂNG CẤP PHẦN CỨNG (LEVEL 2):
 * - Giảm công suất phát từ +9 dBm xuống +3 dBm để cắt mạnh sóng phản xạ đa đường
 *   (multipath) trong phòng 5.32m x 3.28m, giúp tín hiệu phân tầng theo khoảng cách rõ hơn.
 * - Lệch pha chu kỳ quảng bá theo từng Anchor (số nguyên tố cùng nhau) để 3 Anchor không
 *   bị khóa pha đụng gói tin liên tục trên 3 kênh 37/38/39:
 *     + A1: 25–33 ms  |  A2: 29–37 ms  |  A3: 31–41 ms
 *
 * HƯỚNG DẪN NẠP:
 * - Đổi ANCHOR_INDEX thành 1 (A1), 2 (A2), 3 (A3) trước khi nạp cho từng mạch.
 * - Lưu ý xoay mặt anten PCB của cả 3 Anchor hướng thẳng vào lòng phòng (đặc biệt A2).
 * ======================================================================================
 */

#include <Arduino.h>
#include <BLE.h>

// ==========================================
// 1. CẤU HÌNH ĐỊNH DANH & RF ANCHOR
// ==========================================
#ifndef ANCHOR_INDEX
#define ANCHOR_INDEX      2       // Đổi thành 1 (A1), 2 (A2), 3 (A3) cho từng mạch trước khi nạp
#endif
#define TARGET_MAJOR      10001
#define TX_POWER_DBM      3       // +3 dBm tối ưu cho phòng 17.4 m² (có thể thử 0 nếu vẫn phản xạ mạnh)
#define MEASURED_POWER_1M -62     // RSSI tham chiếu tại 1m tương ứng mức phát +3 dBm
#define LED_PIN           2

// Lệch pha chu kỳ quảng bá (ms) theo từng Anchor để chống đụng gói tin đồng pha
#if ANCHOR_INDEX == 1
  #define ADV_INTERVAL_MIN_MS 25
  #define ADV_INTERVAL_MAX_MS 33
#elif ANCHOR_INDEX == 2
  #define ADV_INTERVAL_MIN_MS 29
  #define ADV_INTERVAL_MAX_MS 37
#elif ANCHOR_INDEX == 3
  #define ADV_INTERVAL_MIN_MS 31
  #define ADV_INTERVAL_MAX_MS 41
#else
  #define ADV_INTERVAL_MIN_MS 33
  #define ADV_INTERVAL_MAX_MS 43
#endif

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

    // 2. Đặt công suất phát tối ưu cho phòng nhỏ (+3 dBm thay vì +9 dBm để giảm multipath)
    BLE.setPower(TX_POWER_DBM);
    Serial.printf("[RF] Công suất phát: %+d dBm (yêu cầu %+d dBm)\n", BLE.getPower(), TX_POWER_DBM);

    // 3. Cấu hình gói tin Apple iBeacon (Minor = ANCHOR_INDEX để Tag phân biệt A1/A2/A3)
    BLEBeacon beacon;
    beacon.setManufacturerId(0x004C);
    beacon.setProximityUUID(PROXIMITY_UUID);
    beacon.setMajor(TARGET_MAJOR);
    beacon.setMinor(ANCHOR_INDEX);
    beacon.setSignalPower(MEASURED_POWER_1M);

    // 4. Cấu hình Advertising lệch pha theo từng Anchor
    // Dùng ConnectableScannable (ADV_IND) để chip BLE 4.2 không kẹp min interval về 100ms
    BLEAdvertising adv = BLE.getAdvertising();
    BLEAdvertisementData advData = beacon.getAdvertisementData();
    advData.setFlags(BLEAdvFlag::GeneralDisc | BLEAdvFlag::BrEdrNotSupported);

    adv.setAdvertisementData(advData);
    adv.setInterval(ADV_INTERVAL_MIN_MS, ADV_INTERVAL_MAX_MS);
    adv.setType(BLEAdvType::ConnectableScannable);

    BTStatus advStatus = adv.start();
    if (!advStatus) {
        Serial.printf("[LỖI] adv.start thất bại: %s\n", advStatus.toString());
    } else {
        Serial.printf("[BLE] Đang phát iBeacon A%d (Major=%u, Minor=%u) mỗi %d-%dms...\n",
                      ANCHOR_INDEX, TARGET_MAJOR, ANCHOR_INDEX,
                      ADV_INTERVAL_MIN_MS, ADV_INTERVAL_MAX_MS);
    }
}

void loop() {
    // Nháy LED nhẹ mỗi 2 giây báo Anchor đang phát ổn định
    if (millis() - lastHeartbeat >= 2000) {
        lastHeartbeat = millis();
        digitalWrite(LED_PIN, HIGH);
        delay(40);
        digitalWrite(LED_PIN, LOW);
        Serial.printf("[A%d] Đang phát ổn định | Uptime: %lu s | Tx: %+d dBm | Adv: %d-%dms\n",
                      ANCHOR_INDEX, millis() / 1000, BLE.getPower(),
                      ADV_INTERVAL_MIN_MS, ADV_INTERVAL_MAX_MS);
    }
    delay(50);
}
