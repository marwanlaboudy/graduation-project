import serial
import time

ser = serial.Serial("/dev/cu.usbserial-0001", 921600, timeout=2)
time.sleep(2)
ser.reset_input_buffer()

data = ser.read(350)

print("Bytes received:", len(data))
print("First 50 bytes:", data[:50].hex(" "))
print("Header positions:", [
    i for i in range(len(data) - 1)
    if data[i] == 0xA5 and data[i + 1] == 0x5A
])

ser.close()