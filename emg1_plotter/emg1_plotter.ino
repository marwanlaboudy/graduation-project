
static constexpr int EMG1_PIN = 34;
static constexpr int EMG2_PIN = 35;
static constexpr int EMG3_PIN = 32;

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);

  analogSetPinAttenuation(EMG1_PIN, ADC_11db);
  analogSetPinAttenuation(EMG2_PIN, ADC_11db);
  analogSetPinAttenuation(EMG3_PIN, ADC_11db);
}

void loop() {
  int emg1 = analogRead(EMG1_PIN);
  int emg2 = analogRead(EMG2_PIN);
  int emg3 = analogRead(EMG3_PIN);

  Serial.print("EMG1:");
  Serial.print(emg1);

  Serial.print("\tEMG2:");
  Serial.print(emg2);

  Serial.print("\tEMG3:");
  Serial.print(emg3);

  Serial.print("\tMin:");
  Serial.print(1500);

  Serial.print("\tMax:");
  Serial.println(2500);

  delay(5);
}
