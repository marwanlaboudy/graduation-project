/*
 * EMG + MPU6050 High-Frequency Binary Acquisition Firmware (ESP32 DevKit V1)
 *
 * Architecture:
 *   - Core 1 (emgTask, triggered by 500 us esp_timer):
 *       2,000 Hz raw 12-bit EMG acquisition on GPIO 34, 35, 32.
 *       Copies latest IMU snapshot via spinlock and pushes 35-byte CRC-protected
 *       packets into a lock-free SPSC ring buffer (never blocks on Serial or I2C).
 *   - Core 0 (imuTask):
 *       100 Hz (10 ms) independent MPU6050 I2C acquisition (SDA=21, SCL=22, 400 kHz).
 *   - Core 0 (serialTxTask):
 *       Drains the SPSC ring buffer to USB Serial at 921600 baud.
 *
 * Binary Packet Format (35 bytes, little-endian, packed):
 *   Offset  Size  Type      Field
 *   ------  ----  --------  --------------------------------------------------
 *   0       2     uint8[2]  header            (0xA5, 0x5A)
 *   2       4     uint32    sequence          (monotonic sample counter)
 *   6       4     uint32    timestamp_us      (ESP32 micros() at EMG read)
 *   10      2     uint16    emg1              (raw 12-bit ADC, GPIO 34)
 *   12      2     uint16    emg2              (raw 12-bit ADC, GPIO 35)
 *   14      2     uint16    emg3              (raw 12-bit ADC, GPIO 32)
 *   16      2     int16     ax                (MPU6050 raw accel X, +/-2g)
 *   18      2     int16     ay                (MPU6050 raw accel Y, +/-2g)
 *   20      2     int16     az                (MPU6050 raw accel Z, +/-2g)
 *   22      2     int16     gx                (MPU6050 raw gyro X, +/-250 dps)
 *   24      2     int16     gy                (MPU6050 raw gyro Y, +/-250 dps)
 *   26      2     int16     gz                (MPU6050 raw gyro Z, +/-250 dps)
 *   28      2     uint16    imu_age_us        (us since last IMU read; 0xFFFF if none)
 *   30      1     uint8     flags             (diagnostic bitmask, see FLAG_*)
 *   31      1     uint8     missed_deadlines  (wrapping uint8 cumulative misses)
 *   32      1     uint8     tx_overflows      (wrapping uint8 cumulative TX drops)
 *   33      2     uint16    crc16             (CRC-16/CCITT-FALSE over bytes 0..32)
 *
 * Bandwidth at 2,000 Hz: 35 * 2000 = 70,000 B/s (~75.9% of 92,160 B/s at 921600 8N1)
 */

#include <Arduino.h>
#include <Wire.h>
#include <stdint.h>
#include <string.h>
#include "esp_timer.h"

// ================================
// PIN & ACQUISITION CONFIGURATION
// ================================
static constexpr int EMG1_PIN = 34;
static constexpr int EMG2_PIN = 35;
static constexpr int EMG3_PIN = 32;

static constexpr int I2C_SDA_PIN = 21;
static constexpr int I2C_SCL_PIN = 22;
static constexpr uint32_t I2C_CLOCK_HZ = 400000;

static constexpr uint32_t SERIAL_BAUD = 921600;
static constexpr size_t SERIAL_TX_BUF_SIZE = 4096;

static constexpr uint32_t EMG_PERIOD_US = 500;           // 2,000 Hz
static constexpr uint32_t DEADLINE_TOLERANCE_US = 750;   // >250 us late counts as missed
static constexpr uint32_t IMU_PERIOD_MS = 10;            // 100 Hz

// ================================
// PACKET FORMAT & FLAGS
// ================================
static constexpr uint8_t HEADER_0 = 0xA5;
static constexpr uint8_t HEADER_1 = 0x5A;

static constexpr uint8_t FLAG_IMU_FOUND       = 0x01;
static constexpr uint8_t FLAG_IMU_UPDATED     = 0x02;
static constexpr uint8_t FLAG_DEADLINE_MISSED = 0x04;
static constexpr uint8_t FLAG_TX_OVERFLOW     = 0x08;

struct __attribute__((packed)) SensorPacket {
  uint8_t  header[2];
  uint32_t sequence;
  uint32_t timestamp_us;
  uint16_t emg1;
  uint16_t emg2;
  uint16_t emg3;
  int16_t  ax;
  int16_t  ay;
  int16_t  az;
  int16_t  gx;
  int16_t  gy;
  int16_t  gz;
  uint16_t imu_age_us;
  uint8_t  flags;
  uint8_t  missed_deadlines;
  uint8_t  tx_overflows;
  uint16_t crc16;
};

static_assert(sizeof(SensorPacket) == 35, "SensorPacket size must be 35 bytes");

// ================================
// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF)
// ================================
static uint16_t crc16_table[256];

static void initCrc16Table() {
  for (uint16_t i = 0; i < 256; ++i) {
    uint16_t crc = i << 8;
    for (uint8_t bit = 0; bit < 8; ++bit) {
      if (crc & 0x8000) {
        crc = (crc << 1) ^ 0x1021;
      } else {
        crc <<= 1;
      }
    }
    crc16_table[i] = crc;
  }
}

static inline uint16_t computeCrc16(const uint8_t *data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; ++i) {
    crc = (uint16_t)((crc << 8) ^ crc16_table[((crc >> 8) ^ data[i]) & 0xFF]);
  }
  return crc;
}

// ================================
// LOCK-FREE SPSC RING BUFFER
// ================================
static constexpr uint32_t RING_CAPACITY = 512;  // 256 ms @ 2,000 Hz (~18 KB)
static constexpr uint32_t RING_MASK = RING_CAPACITY - 1;

static SensorPacket ringBuffer[RING_CAPACITY];
static volatile uint32_t ringHead = 0;  // Written only by emgTask (Core 1)
static volatile uint32_t ringTail = 0;  // Written only by serialTxTask (Core 0)

// ================================
// MPU6050 STATE & SHARED SNAPSHOT
// ================================
static constexpr int MPU_ADDR_PRIMARY = 0x68;
static constexpr int MPU_ADDR_SECONDARY = 0x69;

static int mpuAddr = MPU_ADDR_PRIMARY;
static bool imuFound = false;

struct ImuSnapshot {
  int16_t  ax;
  int16_t  ay;
  int16_t  az;
  int16_t  gx;
  int16_t  gy;
  int16_t  gz;
  uint32_t timestamp_us;
  uint32_t seq;
  bool     valid;
};

static ImuSnapshot sharedImu = {0, 0, 0, 0, 0, 0, 0, 0, false};
static portMUX_TYPE imuMux = portMUX_INITIALIZER_UNLOCKED;

// ================================
// TASK & TIMER HANDLES
// ================================
static TaskHandle_t emgTaskHandle = nullptr;
static esp_timer_handle_t emgTimer = nullptr;

// ================================
// MPU6050 INITIALIZATION & READ
// ================================
static void initMPU() {
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(I2C_CLOCK_HZ);
  Wire.setTimeOut(5);  // Prevent indefinite I2C hang if bus glitches

  Wire.beginTransmission(MPU_ADDR_PRIMARY);
  if (Wire.endTransmission() == 0) {
    mpuAddr = MPU_ADDR_PRIMARY;
    imuFound = true;
  } else {
    Wire.beginTransmission(MPU_ADDR_SECONDARY);
    if (Wire.endTransmission() == 0) {
      mpuAddr = MPU_ADDR_SECONDARY;
      imuFound = true;
    }
  }

  if (imuFound) {
    // Wake up MPU6050
    Wire.beginTransmission(mpuAddr);
    Wire.write(0x6B);
    Wire.write(0x00);
    Wire.endTransmission(true);

    // Accelerometer +/- 2g (16384 LSB/g)
    Wire.beginTransmission(mpuAddr);
    Wire.write(0x1C);
    Wire.write(0x00);
    Wire.endTransmission(true);

    // Gyroscope +/- 250 deg/s (131 LSB/(deg/s))
    Wire.beginTransmission(mpuAddr);
    Wire.write(0x1B);
    Wire.write(0x00);
    Wire.endTransmission(true);
  }
}

static bool readRawIMU(int16_t &ax, int16_t &ay, int16_t &az,
                       int16_t &gx, int16_t &gy, int16_t &gz) {
  if (!imuFound) {
    return false;
  }

  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) == 0 &&
      Wire.requestFrom(mpuAddr, 14, true) == 14) {
    ax = (int16_t)((Wire.read() << 8) | Wire.read());
    ay = (int16_t)((Wire.read() << 8) | Wire.read());
    az = (int16_t)((Wire.read() << 8) | Wire.read());

    // Skip temperature registers
    Wire.read();
    Wire.read();

    gx = (int16_t)((Wire.read() << 8) | Wire.read());
    gy = (int16_t)((Wire.read() << 8) | Wire.read());
    gz = (int16_t)((Wire.read() << 8) | Wire.read());
    return true;
  }

  return false;
}

// ================================
// CORE 0: 100 Hz IMU TASK
// ================================
static void imuTask(void *param) {
  (void)param;
  TickType_t lastWakeTime = xTaskGetTickCount();
  uint32_t localSeq = 0;

  for (;;) {
    int16_t ax, ay, az, gx, gy, gz;
    if (readRawIMU(ax, ay, az, gx, gy, gz)) {
      uint32_t now_us = (uint32_t)esp_timer_get_time();
      localSeq++;

      portENTER_CRITICAL(&imuMux);
      sharedImu.ax = ax;
      sharedImu.ay = ay;
      sharedImu.az = az;
      sharedImu.gx = gx;
      sharedImu.gy = gy;
      sharedImu.gz = gz;
      sharedImu.timestamp_us = now_us;
      sharedImu.seq = localSeq;
      sharedImu.valid = true;
      portEXIT_CRITICAL(&imuMux);
    }

    vTaskDelayUntil(&lastWakeTime, pdMS_TO_TICKS(IMU_PERIOD_MS));
  }
}

// ================================
// CORE 0: SERIAL TX TASK
// ================================
static void serialTxTask(void *param) {
  (void)param;
  static constexpr uint32_t MAX_BATCH = 16;

  for (;;) {
    uint32_t tail = ringTail;
    uint32_t head = ringHead;
    __sync_synchronize();

    uint32_t available = head - tail;
    if (available == 0) {
      vTaskDelay(1);
      continue;
    }

    uint32_t idx = tail & RING_MASK;
    uint32_t contiguous = RING_CAPACITY - idx;
    uint32_t toSend = available;
    if (toSend > contiguous) {
      toSend = contiguous;
    }
    if (toSend > MAX_BATCH) {
      toSend = MAX_BATCH;
    }

    Serial.write(
      reinterpret_cast<const uint8_t *>(&ringBuffer[idx]),
      toSend * sizeof(SensorPacket)
    );

    __sync_synchronize();
    ringTail = tail + toSend;
  }
}

// ================================
// 2,000 Hz ESP_TIMER CALLBACK
// ================================
static void onEmgTimer(void *arg) {
  (void)arg;
  if (emgTaskHandle != nullptr) {
    xTaskNotifyGive(emgTaskHandle);
  }
}

// ================================
// CORE 1: 2,000 Hz EMG TASK
// ================================
static void emgTask(void *param) {
  (void)param;

  uint32_t sequence = 0;
  uint32_t prevTimestampUs = 0;
  bool hasPrevTimestamp = false;
  uint32_t lastImuSeq = 0;

  uint8_t missedDeadlines = 0;
  uint8_t txOverflows = 0;
  bool overflowSinceLast = false;

  for (;;) {
    uint32_t ticks = ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    uint32_t nowUs = (uint32_t)esp_timer_get_time();

    uint8_t flags = imuFound ? FLAG_IMU_FOUND : 0;

    // Detect missed 500 us sampling deadlines
    bool deadlineMissed = false;
    if (ticks > 1) {
      missedDeadlines = (uint8_t)(missedDeadlines + (ticks - 1));
      deadlineMissed = true;
    } else if (hasPrevTimestamp) {
      uint32_t dtUs = nowUs - prevTimestampUs;
      if (dtUs > DEADLINE_TOLERANCE_US) {
        missedDeadlines = (uint8_t)(missedDeadlines + 1);
        deadlineMissed = true;
      }
    }
    prevTimestampUs = nowUs;
    hasPrevTimestamp = true;

    if (deadlineMissed) {
      flags |= FLAG_DEADLINE_MISSED;
    }

    // Sequential 12-bit ADC reads on ADC1 (GPIO 34, 35, 32)
    uint16_t emg1 = (uint16_t)analogRead(EMG1_PIN);
    uint16_t emg2 = (uint16_t)analogRead(EMG2_PIN);
    uint16_t emg3 = (uint16_t)analogRead(EMG3_PIN);

    // Copy latest 100 Hz IMU snapshot atomically (~1 us)
    ImuSnapshot snap;
    portENTER_CRITICAL(&imuMux);
    snap = sharedImu;
    portEXIT_CRITICAL(&imuMux);

    uint16_t imuAgeUs = 0xFFFF;
    if (snap.valid) {
      uint32_t age = nowUs - snap.timestamp_us;
      imuAgeUs = (age > 0xFFFE) ? 0xFFFE : (uint16_t)age;
      if (snap.seq != lastImuSeq) {
        flags |= FLAG_IMU_UPDATED;
        lastImuSeq = snap.seq;
      }
    }

    uint32_t currentSeq = sequence++;

    // Non-blocking push into SPSC ring buffer
    uint32_t head = ringHead;
    uint32_t tail = ringTail;
    if ((uint32_t)(head - tail) >= RING_CAPACITY) {
      txOverflows = (uint8_t)(txOverflows + 1);
      overflowSinceLast = true;
      continue;
    }

    if (overflowSinceLast) {
      flags |= FLAG_TX_OVERFLOW;
      overflowSinceLast = false;
    }

    SensorPacket &pkt = ringBuffer[head & RING_MASK];
    pkt.header[0] = HEADER_0;
    pkt.header[1] = HEADER_1;
    pkt.sequence = currentSeq;
    pkt.timestamp_us = nowUs;
    pkt.emg1 = emg1;
    pkt.emg2 = emg2;
    pkt.emg3 = emg3;
    pkt.ax = snap.ax;
    pkt.ay = snap.ay;
    pkt.az = snap.az;
    pkt.gx = snap.gx;
    pkt.gy = snap.gy;
    pkt.gz = snap.gz;
    pkt.imu_age_us = imuAgeUs;
    pkt.flags = flags;
    pkt.missed_deadlines = missedDeadlines;
    pkt.tx_overflows = txOverflows;
    pkt.crc16 = computeCrc16(
      reinterpret_cast<const uint8_t *>(&pkt),
      sizeof(SensorPacket) - sizeof(pkt.crc16)
    );

    __sync_synchronize();
    ringHead = head + 1;
  }
}

// ================================
// SETUP & LOOP
// ================================
void setup() {
  initCrc16Table();

  Serial.setTxBufferSize(SERIAL_TX_BUF_SIZE);
  Serial.begin(SERIAL_BAUD);

  analogReadResolution(12);
  analogSetPinAttenuation(EMG1_PIN, ADC_11db);
  analogSetPinAttenuation(EMG2_PIN, ADC_11db);
  analogSetPinAttenuation(EMG3_PIN, ADC_11db);

  initMPU();

  // Core 1: High-priority 2,000 Hz EMG acquisition
  xTaskCreatePinnedToCore(
    emgTask,
    "emg_task",
    4096,
    nullptr,
    configMAX_PRIORITIES - 2,
    &emgTaskHandle,
    1
  );

  // Core 0: Buffered USB Serial transmission
  xTaskCreatePinnedToCore(
    serialTxTask,
    "serial_tx_task",
    4096,
    nullptr,
    3,
    nullptr,
    0
  );

  // Core 0: Independent 100 Hz MPU6050 acquisition
  if (imuFound) {
    xTaskCreatePinnedToCore(
      imuTask,
      "imu_task",
      4096,
      nullptr,
      2,
      nullptr,
      0
    );
  }

  // Start 500 us (2,000 Hz) periodic hardware-backed esp_timer
  const esp_timer_create_args_t timerArgs = {
    .callback = &onEmgTimer,
    .arg = nullptr,
    .dispatch_method = ESP_TIMER_TASK,
    .name = "emg_2khz"
  };
  esp_timer_create(&timerArgs, &emgTimer);
  esp_timer_start_periodic(emgTimer, EMG_PERIOD_US);
}

void loop() {
  // All work runs in dedicated FreeRTOS tasks on Core 0 and Core 1.
  vTaskDelay(pdMS_TO_TICKS(1000));
}
