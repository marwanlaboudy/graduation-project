"""
ESP32 Binary Serial Packet Decoder & Synchronized Rolling Window Buffer.

Matches gradproject.ino and record_data.py:
  - Port: /dev/cu.usbserial-0001
  - Baud: 921600
  - Header: 0xA5 0x5A
  - Packet size: 35 bytes, format: <2sIIHHHhhhhhhHBBBH
  - CRC: CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over first 33 bytes
"""

from __future__ import annotations

import argparse
import math
import struct
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import serial

DEFAULT_PORT = "/dev/cu.usbserial-0001"
DEFAULT_BAUD = 921600

HEADER = b"\xA5\x5A"
PACKET_FORMAT = "<2sIIHHHhhhhhhHBBBH"
PACKET_STRUCT = struct.Struct(PACKET_FORMAT)
PACKET_SIZE = PACKET_STRUCT.size
assert PACKET_SIZE == 35

FLAG_IMU_FOUND = 0x01
FLAG_IMU_UPDATED = 0x02
FLAG_DEADLINE_MISSED = 0x04
FLAG_TX_OVERFLOW = 0x08

ACCEL_SCALE = 9.80665 / 16384.0       # m/s^2 per LSB (+/- 2g)
GYRO_SCALE = (math.pi / 180.0) / 131.0  # rad/s per LSB (+/- 250 dps)


def _build_crc16_table() -> Tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


CRC16_TABLE = _build_crc16_table()


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    table = CRC16_TABLE
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ byte) & 0xFF]
    return crc


def decode_packet(packet_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Decode and verify a 35-byte ESP32 sensor packet. Returns None if invalid."""
    if len(packet_bytes) != PACKET_SIZE:
        return None
    if packet_bytes[:2] != HEADER:
        return None

    values = PACKET_STRUCT.unpack(packet_bytes)
    expected_crc = values[16]
    if crc16_ccitt_false(packet_bytes[:-2]) != expected_crc:
        return None

    sequence = values[1]
    timestamp_us = values[2]
    emg1, emg2, emg3 = values[3:6]
    raw_ax, raw_ay, raw_az = values[6:9]
    raw_gx, raw_gy, raw_gz = values[9:12]
    imu_age_us = values[12]
    flags = values[13]
    missed_deadlines = values[14]
    tx_overflows = values[15]

    return {
        "sequence": sequence,
        "timestamp_us": timestamp_us,
        "emg": (float(emg1), float(emg2), float(emg3)),
        "imu": (
            raw_ax * ACCEL_SCALE,
            raw_ay * ACCEL_SCALE,
            raw_az * ACCEL_SCALE,
            raw_gx * GYRO_SCALE,
            raw_gy * GYRO_SCALE,
            raw_gz * GYRO_SCALE,
        ),
        "imu_age_us": imu_age_us,
        "imu_found": bool(flags & FLAG_IMU_FOUND),
        "imu_updated": bool(flags & FLAG_IMU_UPDATED),
        "imu_valid": bool(flags & FLAG_IMU_FOUND) and imu_age_us != 0xFFFF,
        "flags": flags,
        "missed_deadlines": missed_deadlines,
        "tx_overflows": tx_overflows,
    }


class SerialStreamReader:
    """
    Single-owner background serial reader maintaining synchronized rolling
    windows of 2000 EMG (3 x 2000) and IMU (6 x 2000) samples.
    """

    def __init__(
        self,
        port: str = DEFAULT_PORT,
        baud: int = DEFAULT_BAUD,
        window_size: int = 2000,
    ) -> None:
        self.port = port
        self.baud = baud
        self.window_size = window_size

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Ring buffers: shape (C, window_size)
        self._emg_ring = np.zeros((3, window_size), dtype=np.float64)
        self._imu_ring = np.zeros((6, window_size), dtype=np.float64)
        self._write_idx = 0
        self._sample_count = 0

        # Connection & diagnostic state
        self._connected = False
        self._status_message = "Initializing..."
        self._valid_packets = 0
        self._crc_errors = 0
        self._missing_packets = 0
        self._imu_found = False
        self._imu_valid = False
        self._last_packet_time = 0.0

        # Rate tracking (1-second sliding counters)
        self._rate_window_start = time.monotonic()
        self._rate_emg_packets = 0
        self._rate_imu_updates = 0
        self._emg_rate_hz = 0.0
        self._imu_rate_hz = 0.0

        # Latest sample snapshot
        self._latest_emg = (0.0, 0.0, 0.0)
        self._latest_imu = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="esp32-serial-reader",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            ser: Optional[serial.Serial] = None
            try:
                with self._lock:
                    self._connected = False
                    self._status_message = f"Connecting to {self.port}..."

                ser = serial.Serial(self.port, self.baud, timeout=0.05)
                time.sleep(0.5)
                ser.reset_input_buffer()

                with self._lock:
                    self._connected = True
                    self._status_message = "Connected"
                    self._rate_window_start = time.monotonic()
                    self._rate_emg_packets = 0
                    self._rate_imu_updates = 0

                self._read_loop(ser)

            except serial.SerialException as exc:
                with self._lock:
                    self._connected = False
                    self._status_message = f"Disconnected ({exc})"
                self._stop_event.wait(1.5)
            except Exception as exc:
                with self._lock:
                    self._connected = False
                    self._status_message = f"Serial error ({exc})"
                self._stop_event.wait(1.5)
            finally:
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass

    def _read_loop(self, ser: serial.Serial) -> None:
        buf = bytearray()
        last_seq: Optional[int] = None
        last_valid_time = time.monotonic()

        while not self._stop_event.is_set():
            chunk = ser.read(4096)
            now = time.monotonic()

            if not chunk:
                # Check if stream stalled
                if now - last_valid_time > 2.0:
                    with self._lock:
                        self._emg_rate_hz = 0.0
                        self._imu_rate_hz = 0.0
                        if self._valid_packets == 0:
                            self._status_message = (
                                "Connected (waiting for valid 0xA5 0x5A packets)"
                            )
                continue

            buf.extend(chunk)
            parsed_batch = []
            batch_crc_errors = 0

            while True:
                idx = buf.find(HEADER)
                if idx < 0:
                    if buf[-1:] == HEADER[:1]:
                        buf[:] = buf[-1:]
                    else:
                        buf.clear()
                    break

                if idx > 0:
                    del buf[:idx]

                if len(buf) < PACKET_SIZE:
                    break

                pkt_bytes = bytes(buf[:PACKET_SIZE])
                pkt = decode_packet(pkt_bytes)
                if pkt is None:
                    del buf[:1]
                    batch_crc_errors += 1
                    continue

                del buf[:PACKET_SIZE]
                parsed_batch.append(pkt)

            if not parsed_batch and batch_crc_errors == 0:
                continue

            if parsed_batch:
                last_valid_time = now

            with self._lock:
                self._crc_errors += batch_crc_errors

                for pkt in parsed_batch:
                    seq = pkt["sequence"]
                    if last_seq is not None:
                        expected = (last_seq + 1) & 0xFFFFFFFF
                        if seq != expected:
                            gap = (seq - expected) & 0xFFFFFFFF
                            if gap < 100_000:
                                self._missing_packets += gap
                    last_seq = seq

                    pos = self._write_idx
                    self._emg_ring[:, pos] = pkt["emg"]
                    self._imu_ring[:, pos] = pkt["imu"]
                    self._write_idx = (pos + 1) % self.window_size
                    if self._sample_count < self.window_size:
                        self._sample_count += 1

                    self._valid_packets += 1
                    self._rate_emg_packets += 1
                    if pkt["imu_updated"]:
                        self._rate_imu_updates += 1

                    self._imu_found = pkt["imu_found"]
                    self._imu_valid = pkt["imu_valid"]
                    self._latest_emg = pkt["emg"]
                    self._latest_imu = pkt["imu"]
                    self._last_packet_time = now

                elapsed = now - self._rate_window_start
                if elapsed >= 1.0:
                    self._emg_rate_hz = self._rate_emg_packets / elapsed
                    self._imu_rate_hz = self._rate_imu_updates / elapsed
                    self._rate_window_start = now
                    self._rate_emg_packets = 0
                    self._rate_imu_updates = 0

                if self._valid_packets > 0:
                    self._status_message = "Connected"

    def get_window(self) -> Optional[Tuple[np.ndarray, np.ndarray, bool]]:
        """
        Return chronologically ordered copies of (emg_window, imu_window, imu_valid)
        with shapes (3, window_size) and (6, window_size), or None if buffer not full.
        """
        with self._lock:
            if self._sample_count < self.window_size:
                return None
            idx = self._write_idx
            if idx == 0:
                emg = self._emg_ring.copy()
                imu = self._imu_ring.copy()
            else:
                emg = np.concatenate(
                    (self._emg_ring[:, idx:], self._emg_ring[:, :idx]), axis=1
                )
                imu = np.concatenate(
                    (self._imu_ring[:, idx:], self._imu_ring[:, :idx]), axis=1
                )
            return emg, imu, self._imu_valid

    def get_status(self, waveform_points: int = 200) -> Dict[str, Any]:
        """Return thread-safe telemetry snapshot + downsampled EMG waveforms for UI."""
        with self._lock:
            n = self._sample_count
            idx = self._write_idx
            step = max(1, self.window_size // waveform_points)

            if n > 0:
                if n < self.window_size:
                    emg_ordered = self._emg_ring[:, :n]
                elif idx == 0:
                    emg_ordered = self._emg_ring
                else:
                    emg_ordered = np.concatenate(
                        (self._emg_ring[:, idx:], self._emg_ring[:, :idx]), axis=1
                    )
                waveforms = [
                    emg_ordered[ch, ::step].round(1).tolist() for ch in range(3)
                ]
            else:
                waveforms = [[], [], []]

            stream_active = (
                self._connected
                and self._valid_packets > 0
                and (time.monotonic() - self._last_packet_time) < 2.0
            )

            return {
                "connected": self._connected,
                "stream_active": stream_active,
                "status_message": self._status_message,
                "port": self.port,
                "baud": self.baud,
                "buffer_samples": n,
                "window_size": self.window_size,
                "valid_packets": self._valid_packets,
                "crc_errors": self._crc_errors,
                "missing_packets": self._missing_packets,
                "emg_rate_hz": round(self._emg_rate_hz, 1),
                "imu_rate_hz": round(self._imu_rate_hz, 1),
                "imu_found": self._imu_found,
                "imu_valid": self._imu_valid,
                "latest_emg": [round(v, 1) for v in self._latest_emg],
                "latest_imu": [round(v, 4) for v in self._latest_imu],
                "waveforms": waveforms,
            }


def run_serial_test(port: str, baud: int, duration: float) -> int:
    """Standalone verification of ESP32 binary packet decoding."""
    print(f"Testing ESP32 binary serial decoding on {port} @ {baud} baud for {duration:.1f}s...")
    reader = SerialStreamReader(port=port, baud=baud, window_size=2000)
    reader.start()
    try:
        start = time.monotonic()
        while time.monotonic() - start < duration:
            time.sleep(0.5)
            st = reader.get_status(waveform_points=10)
            print(
                f"  Status: {st['status_message']} | "
                f"Valid: {st['valid_packets']} | "
                f"CRC err: {st['crc_errors']} | "
                f"Missing: {st['missing_packets']} | "
                f"EMG Hz: {st['emg_rate_hz']} | "
                f"IMU Hz: {st['imu_rate_hz']} | "
                f"IMU found: {st['imu_found']} | "
                f"EMG: {st['latest_emg']} | "
                f"IMU: {[round(x, 2) for x in st['latest_imu']]}"
            )
    finally:
        reader.stop()

    st = reader.get_status(waveform_points=10)
    print("\n--- Serial Decoding Test Summary ---")
    print(f"Valid packets decoded: {st['valid_packets']}")
    print(f"CRC errors:            {st['crc_errors']}")
    print(f"Missing packets:       {st['missing_packets']}")
    print(f"EMG rate:              {st['emg_rate_hz']} Hz")
    print(f"IMU rate:              {st['imu_rate_hz']} Hz")
    print(f"IMU found/valid:       {st['imu_found']} / {st['imu_valid']}")
    if st["valid_packets"] == 0:
        print(
            "\n[!] No valid 0xA5 0x5A packets decoded. "
            "Make sure gradproject.ino (921600 baud binary firmware) is flashed on the ESP32 "
            "and no other program (e.g. Arduino Serial Monitor) is using the port."
        )
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test ESP32 binary serial packet decoding.")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()
    raise SystemExit(run_serial_test(args.port, args.baud, args.duration))
