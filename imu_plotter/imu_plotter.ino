/*
 * MPU6050 IMU-Only Serial Plotter Test (ESP32 DevKit V1)
 *
 * Wiring (matches gradproject.ino):
 *   - SDA: GPIO 21
 *   - SCL: GPIO 22
 *   - Baud: 115200 (for Arduino IDE Serial Plotter)
 *   - Rate: 100 Hz (10 ms)
 *
 * Outputs:
 *   AX, AY, AZ in m/s^2 (+/- 2g)
 *   GX, GY, GZ in rad/s (+/- 250 deg/s)
 */

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdint.h>

static constexpr int I2C_SDA_PIN = 21;
static constexpr int I2C_SCL_PIN = 22;
static constexpr uint32_t I2C_CLOCK_HZ = 400000;

static constexpr int MPU_ADDR_PRIMARY = 0x68;
static constexpr int MPU_ADDR_SECONDARY = 0x69;

static constexpr float ACCEL_SCALE = 9.80665f / 16384.0f;         // m/s^2 per LSB
static constexpr float GYRO_SCALE = (M_PI / 180.0f) / 131.0f;     // rad/s per LSB

static int mpuAddr = MPU_ADDR_PRIMARY;
static bool imuFound = false;

static bool initMPU() {
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(I2C_CLOCK_HZ);
  Wire.setTimeOut(5);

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

  if (!imuFound) {
    return false;
  }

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

  return true;
}

static bool readRawIMU(int16_t &ax, int16_t &ay, int16_t &az,
                       int16_t &gx, int16_t &gy, int16_t &gz) {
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

void setup() {
  Serial.begin(115200);
  delay(200);

  if (!initMPU()) {
    Serial.println("MPU6050 not found on SDA=21, SCL=22 (checked 0x68 and 0x69).");
  }
}

void loop() {
  if (!imuFound) {
    // Retry every second until connected
    delay(1000);
    initMPU();
    return;
  }

  int16_t rawAx, rawAy, rawAz, rawGx, rawGy, rawGz;
  if (readRawIMU(rawAx, rawAy, rawAz, rawGx, rawGy, rawGz)) {
    float ax = rawAx * ACCEL_SCALE;
    float ay = rawAy * ACCEL_SCALE;
    float az = rawAz * ACCEL_SCALE;
    float gx = rawGx * GYRO_SCALE;
    float gy = rawGy * GYRO_SCALE;
    float gz = rawGz * GYRO_SCALE;

    Serial.print("AX:");
    Serial.print(ax, 3);
    Serial.print("\tAY:");
    Serial.print(ay, 3);
    Serial.print("\tAZ:");
    Serial.print(az, 3);
    Serial.print("\tGX:");
    Serial.print(gx, 3);
    Serial.print("\tGY:");
    Serial.print(gy, 3);
    Serial.print("\tGZ:");
    Serial.println(gz, 3);
  }

  delay(10); // ~100 Hz
}
