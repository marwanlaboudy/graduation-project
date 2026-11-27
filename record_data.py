import csv
import json
import math
import os
import queue
import re
import struct
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial
from serial.tools import list_ports

# ==========================================================
# SETTINGS
# ==========================================================

PORT = "/dev/cu.usbserial-0001"
BAUD = 921600

TARGET_SAMPLE_RATE = 2000

UPLOAD_TO_GOOGLE_SHEETS = False  # Disabled: trials are saved locally to CSV

TRIALS_DIR = "trials"

GOOGLE_SCRIPT_URL = (
    "https://script.google.com/macros/s/"
    "AKfycbyt6pNPfMxnHiz5Luosd8oFrZiklucMLHdayXJ2gUXPsP6RdlAp-HViLdwX-3ieBrOSfg/exec"
)

MASTER_FILE = "wristband_master_trials.csv"

# ==========================================================
# BINARY PACKET CONFIGURATION (MUST MATCH gradproject.ino)
# ==========================================================
#
# Offset  Size  Type      Field
# ------  ----  --------  ------------------------------------------
# 0       2     2s        header            (0xA5, 0x5A)
# 2       4     I         sequence          (monotonic uint32)
# 6       4     I         timestamp_us      (ESP32 micros() at EMG)
# 10      2     H         emg1              (raw 12-bit ADC, GPIO 34)
# 12      2     H         emg2              (raw 12-bit ADC, GPIO 35)
# 14      2     H         emg3              (raw 12-bit ADC, GPIO 32)
# 16      2     h         ax                (MPU6050 raw accel X)
# 18      2     h         ay                (MPU6050 raw accel Y)
# 20      2     h         az                (MPU6050 raw accel Z)
# 22      2     h         gx                (MPU6050 raw gyro X)
# 24      2     h         gy                (MPU6050 raw gyro Y)
# 26      2     h         gz                (MPU6050 raw gyro Z)
# 28      2     H         imu_age_us        (us since last IMU read)
# 30      1     B         flags             (status bitmask)
# 31      1     B         missed_deadlines  (wrapping uint8 misses)
# 32      1     B         tx_overflows      (wrapping uint8 TX drops)
# 33      2     H         crc16             (CRC-16/CCITT-FALSE)
#
# Total = 35 bytes

HEADER = b"\xA5\x5A"

PACKET_FORMAT = "<2sIIHHHhhhhhhHBBBH"
PACKET_STRUCT = struct.Struct(PACKET_FORMAT)
PACKET_SIZE = PACKET_STRUCT.size

assert PACKET_SIZE == 35

FLAG_IMU_FOUND = 0x01
FLAG_IMU_UPDATED = 0x02
FLAG_DEADLINE_MISSED = 0x04
FLAG_TX_OVERFLOW = 0x08

ACCEL_SCALE = 9.80665 / 16384.0
GYRO_SCALE = (math.pi / 180.0) / 131.0


def _build_crc16_table():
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


def crc16_ccitt_false(data):
    crc = 0xFFFF
    table = CRC16_TABLE
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ byte) & 0xFF]
    return crc


# ==========================================================
# GOOGLE SHEETS DATA STRUCTURE (PRESERVED FOR COMPATIBILITY)
# ==========================================================

HEADERS = [
    "Timestamp",
    "Elapsed_ms",
    "Person_ID",
    "Trial_ID",
    "Gesture_Type",
    "Phase",
    "Label",

    "Raw_EMG1", 
    "Clean_EMG1",

    "Raw_EMG2",
    "Clean_EMG2",

    "Raw_EMG3",
    "Clean_EMG3",

    "AX", "AY", "AZ",
    "GX", "GY", "GZ",

    "Sequence",
    "ESP32_Timestamp_us",
]


# ==========================================================
# GOOGLE SHEETS FUNCTIONS
# ==========================================================

def extract_html_error(response_text):
    if "accounts.google.com" in response_text:
        return "Google authentication failed."

    title = re.search(
        r"<title>(.*?)</title>",
        response_text,
        re.IGNORECASE,
    )
    if title:
        return title.group(1)

    clean = re.sub(r"<[^>]+>", " ", response_text)
    return " ".join(clean.split())[:300]


def upload_trial(records, timeout=60):
    body = json.dumps(records).encode("utf-8")

    request = urllib.request.Request(
        GOOGLE_SCRIPT_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_text = response.read().decode("utf-8", errors="replace")

        result = json.loads(response_text)

        if not result.get("success", False):
            raise RuntimeError(
                result.get("error", "Google Apps Script reported failure")
            )

        return result

    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code}: {extract_html_error(detail)}"
        )

    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed: {exc.reason}")


def check_google_endpoint():
    test_payload = [{"_test_ping": True}]

    try:
        upload_trial(test_payload, timeout=10)
        return True, "Google Sheets endpoint is online."
    except Exception as exc:
        return False, str(exc)


def upload_in_batches(records, batch_size=3000):
    total_uploaded = 0

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        print(f"Sending {len(batch)} rows to Google Sheets...")
        result = upload_trial(batch)
        added = result.get("rowsAdded", len(batch))
        total_uploaded += added

        print(
            f"[+] Uploaded batch "
            f"{start + 1}-{start + len(batch)} "
            f"({added} rows)"
        )

    return total_uploaded


# ==========================================================
# TRIAL ID MANAGEMENT
# ==========================================================

def get_next_trial_id():
    existing_ids = []

    for search_dir in [TRIALS_DIR, "."]:
        if os.path.exists(search_dir):
            for filename in os.listdir(search_dir):
                match = re.match(r"^trial_(\d+)\.csv$", filename, re.IGNORECASE)
                if match:
                    existing_ids.append(int(match.group(1)))

    if os.path.exists(MASTER_FILE):
        try:
            with open(MASTER_FILE, "r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    value = row.get("Trial_ID", "")
                    if value.isdigit():
                        existing_ids.append(int(value))
        except Exception:
            pass

    return max(existing_ids) + 1 if existing_ids else 1


# ==========================================================
# BINARY PACKET DECODER
# ==========================================================

def decode_packet(packet_bytes):
    if len(packet_bytes) != PACKET_SIZE:
        return None

    if packet_bytes[:2] != HEADER:
        return None

    values = PACKET_STRUCT.unpack(packet_bytes)

    expected_crc = values[16]
    computed_crc = crc16_ccitt_false(packet_bytes[:-2])
    if computed_crc != expected_crc:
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
        "Sequence": sequence,
        "ESP32_Timestamp_us": timestamp_us,

        "Raw_EMG1": emg1,
        "Raw_EMG2": emg2,
        "Raw_EMG3": emg3,

        "Clean_EMG1": "",
        "Clean_EMG2": "",
        "Clean_EMG3": "",

        "AX": round(raw_ax * ACCEL_SCALE, 5),
        "AY": round(raw_ay * ACCEL_SCALE, 5),
        "AZ": round(raw_az * ACCEL_SCALE, 5),

        "GX": round(raw_gx * GYRO_SCALE, 5),
        "GY": round(raw_gy * GYRO_SCALE, 5),
        "GZ": round(raw_gz * GYRO_SCALE, 5),

        "_imu_age_us": imu_age_us,
        "_flags": flags,
        "_missed_deadlines": missed_deadlines,
        "_tx_overflows": tx_overflows,
    }


# ==========================================================
# KEYBOARD CONTROL
# ==========================================================

def keyboard_worker(events, stop_event):
    while not stop_event.is_set():
        try:
            command = input()
        except EOFError:
            events.put("q")
            return

        command = command.strip().lower()

        if command == "q":
            events.put("q")
            return
        elif command == "":
            events.put("enter")


# ==========================================================
# BINARY SERIAL READER
# ==========================================================

def serial_reader(
    ser,
    events,
    state,
    state_lock,
    rows,
    rows_lock,
    stats,
):
    packet_buffer = bytearray()

    first_timestamp = None
    session_start = None

    last_recorded_seq = None
    last_recorded_ts = None
    last_esp32_missed = None
    last_esp32_overflow = None

    while True:
        with state_lock:
            if not state["recording"]:
                break

        try:
            incoming = ser.read(4096)
            if not incoming:
                continue

            packet_buffer.extend(incoming)

            while True:
                index = packet_buffer.find(HEADER)

                if index < 0:
                    if packet_buffer[-1:] == HEADER[:1]:
                        packet_buffer[:] = packet_buffer[-1:]
                    else:
                        packet_buffer.clear()
                    break

                if index > 0:
                    del packet_buffer[:index]

                if len(packet_buffer) < PACKET_SIZE:
                    break

                packet_bytes = bytes(packet_buffer[:PACKET_SIZE])
                parsed = decode_packet(packet_bytes)

                if parsed is None:
                    # Resync by advancing 1 byte in case 0xA5 0x5A appeared in payload
                    del packet_buffer[:1]
                    with state_lock:
                        if state["started"]:
                            stats["crc_errors"] += 1
                        else:
                            stats["pre_crc_errors"] += 1
                    continue

                del packet_buffer[:PACKET_SIZE]
                stats["received_packets"] += 1

                flags = parsed["_flags"]
                stats["imu_found"] = bool(flags & FLAG_IMU_FOUND)

                with state_lock:
                    if not state["started"]:
                        continue
                    if not state["recording"]:
                        break
                    phase = state["phase"]
                    label = state["label"]

                sequence = parsed["Sequence"]
                timestamp_us = parsed["ESP32_Timestamp_us"]
                esp32_missed = parsed["_missed_deadlines"]
                esp32_overflow = parsed["_tx_overflows"]

                if first_timestamp is None:
                    first_timestamp = timestamp_us
                    session_start = datetime.now().astimezone()
                    last_esp32_missed = esp32_missed
                    last_esp32_overflow = esp32_overflow
                else:
                    # Sequence continuity check (only within recorded trial)
                    expected = (last_recorded_seq + 1) & 0xFFFFFFFF
                    if sequence != expected:
                        missing = (sequence - expected) & 0xFFFFFFFF
                        stats["missing_packets"] += missing
                    else:
                        dt_us = (timestamp_us - last_recorded_ts) & 0xFFFFFFFF
                        stats["dt_count"] += 1
                        stats["dt_sum_us"] += dt_us
                        if stats["dt_min_us"] is None or dt_us < stats["dt_min_us"]:
                            stats["dt_min_us"] = dt_us
                        if stats["dt_max_us"] is None or dt_us > stats["dt_max_us"]:
                            stats["dt_max_us"] = dt_us

                    # Wrapping uint8 deltas for ESP32-side diagnostics
                    stats["esp32_missed_deadlines"] += (
                        (esp32_missed - last_esp32_missed) & 0xFF
                    )
                    stats["esp32_tx_overflows"] += (
                        (esp32_overflow - last_esp32_overflow) & 0xFF
                    )
                    last_esp32_missed = esp32_missed
                    last_esp32_overflow = esp32_overflow

                last_recorded_seq = sequence
                last_recorded_ts = timestamp_us

                if flags & FLAG_IMU_UPDATED:
                    stats["imu_updates"] += 1

                elapsed_us = (timestamp_us - first_timestamp) & 0xFFFFFFFF
                elapsed_ms = elapsed_us / 1000.0
                sample_datetime = session_start + timedelta(milliseconds=elapsed_ms)

                row = {
                    "Timestamp": sample_datetime.isoformat(timespec="milliseconds"),
                    "Elapsed_ms": round(elapsed_ms, 3),
                    "Person_ID": state["person_id"],
                    "Trial_ID": state["trial_id"],
                    "Gesture_Type": state["gesture_type"],
                    "Phase": phase,
                    "Label": label,
                    "Raw_EMG1": parsed["Raw_EMG1"],
                    "Clean_EMG1": "",
                    "Raw_EMG2": parsed["Raw_EMG2"],
                    "Clean_EMG2": "",
                    "Raw_EMG3": parsed["Raw_EMG3"],
                    "Clean_EMG3": "",
                    "AX": parsed["AX"],
                    "AY": parsed["AY"],
                    "AZ": parsed["AZ"],
                    "GX": parsed["GX"],
                    "GY": parsed["GY"],
                    "GZ": parsed["GZ"],
                    "Sequence": sequence,
                    "ESP32_Timestamp_us": timestamp_us,
                }

                with rows_lock:
                    rows.append(row)

                stats["recorded_packets"] += 1

                if stats["recorded_packets"] % 2000 == 0:
                    avg_rate = (
                        (stats["recorded_packets"] - 1) * 1_000_000.0 / elapsed_us
                        if elapsed_us > 0
                        else 0.0
                    )
                    events.put({
                        "status": (
                            stats["recorded_packets"],
                            avg_rate,
                            stats["missing_packets"],
                            stats["crc_errors"],
                            stats["esp32_missed_deadlines"],
                            stats["esp32_tx_overflows"],
                            stats["imu_found"],
                        )
                    })

        except Exception as exc:
            stats["reader_error"] = str(exc)
            break


# ==========================================================
# SAVE LOCAL DATA
# ==========================================================

def save_trial(records, trial_id, diagnostics):
    os.makedirs(TRIALS_DIR, exist_ok=True)
    filename = os.path.join(TRIALS_DIR, f"trial_{trial_id}.csv")

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(records)

    print(f"[+] Trial backup saved: {filename}")

    diag_filename = os.path.join(TRIALS_DIR, f"trial_{trial_id}_diagnostics.json")
    with open(diag_filename, "w", encoding="utf-8") as file:
        json.dump(diagnostics, file, indent=2)

    print(f"[+] Trial diagnostics saved: {diag_filename}")

    master_exists = (
        os.path.exists(MASTER_FILE)
        and os.path.getsize(MASTER_FILE) > 0
    )

    with open(MASTER_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HEADERS)
        if not master_exists:
            writer.writeheader()
        writer.writerows(records)

    print(f"[+] Master dataset updated: {MASTER_FILE}")

    return filename


# ==========================================================
# PLOT TRIAL DATA
# ==========================================================

def plot_trial(records, trial_id, active_gesture=None):
    """
    Plots multi-channel EMG signals and activation regions for the trial that was just recorded.
    """
    if not records:
        print("[!] No records available to plot.")
        return

    print(f"\n[+] Generating instant plot for Trial {trial_id}...")
    try:
        trial_df = pd.DataFrame(records)

        # Normalize column names for easier indexing
        trial_df.columns = [c.strip() for c in trial_df.columns]

        # Convert key columns to numeric
        numeric_cols = ["Elapsed_ms", "Label"] + [
            col for col in trial_df.columns if "EMG" in col
        ]
        for col in numeric_cols:
            if col in trial_df.columns:
                trial_df[col] = pd.to_numeric(trial_df[col], errors="coerce")

        # Sort chronologically to prevent line zig-zagging
        trial_df = trial_df.sort_values("Elapsed_ms").reset_index(drop=True)

        # Identify EMG channels available dynamically (up to 3 channels)
        channels = []
        for i in range(1, 4):
            raw_col = f"Raw_EMG{i}"
            clean_col = f"Clean_EMG{i}"
            if raw_col in trial_df.columns or clean_col in trial_df.columns:
                channels.append((i, raw_col, clean_col))

        gesture_info = f" ({active_gesture})" if active_gesture else ""

        if not channels:
            # Try plotting single EMG if that's what's available
            emg_col = (
                "EMG"
                if "EMG" in trial_df.columns
                else (
                    "Clean_EMG"
                    if "Clean_EMG" in trial_df.columns
                    else None
                )
            )
            if emg_col:
                fig, ax = plt.subplots(figsize=(14, 6))
                ax.plot(
                    trial_df["Elapsed_ms"],
                    trial_df[emg_col],
                    label=emg_col,
                    color="#1f77b4",
                )
                if "Label" in trial_df.columns:
                    is_active = trial_df["Label"] == 1
                    if is_active.any():
                        ax.fill_between(
                            trial_df["Elapsed_ms"],
                            ax.get_ylim()[0],
                            ax.get_ylim()[1],
                            where=is_active,
                            color="royalblue",
                            alpha=0.15,
                            label="Active (Label=1)",
                        )
                ax.set_title(
                    f"Trial {trial_id} EMG Signal{gesture_info}",
                    fontsize=12,
                    fontweight="bold",
                )
                ax.set_xlabel("Elapsed Time (ms)")
                ax.set_ylabel("Amplitude")
                ax.legend(loc="upper right")
                ax.grid(True, linestyle=":", alpha=0.6)
                plt.tight_layout()
                os.makedirs(TRIALS_DIR, exist_ok=True)
                fig_filename = os.path.join(TRIALS_DIR, f"trial_{trial_id}.png")
                plt.savefig(fig_filename, dpi=120)
                print(f"[+] Trial plot saved: {fig_filename}")
                plt.show()
                plt.close("all")
        else:
            # Plot multi-channel layout
            fig, axes = plt.subplots(
                len(channels), 1, figsize=(15, 3.5 * len(channels)), sharex=True
            )
            if len(channels) == 1:
                axes = [axes]

            colors = ["tab:blue", "tab:orange", "tab:green"]

            for idx, (ch_num, raw_col, clean_col) in enumerate(channels):
                ax = axes[idx]

                if raw_col in trial_df.columns:
                    ax.plot(
                        trial_df["Elapsed_ms"],
                        trial_df[raw_col],
                        color=colors[idx % len(colors)],
                        alpha=0.45,
                        label=f"Raw EMG {ch_num}",
                    )
                if clean_col in trial_df.columns and trial_df[clean_col].notna().any():
                    ax.plot(
                        trial_df["Elapsed_ms"],
                        trial_df[clean_col],
                        color="black",
                        linewidth=1.1,
                        label=f"Clean EMG {ch_num}",
                    )

                # Highlight active regions
                if "Label" in trial_df.columns:
                    is_active = trial_df["Label"] == 1
                    if is_active.any():
                        blocks = (is_active != is_active.shift()).cumsum()
                        for _, group in trial_df[is_active].groupby(blocks):
                            ax.axvspan(
                                group["Elapsed_ms"].iloc[0],
                                group["Elapsed_ms"].iloc[-1],
                                color="royalblue",
                                alpha=0.15,
                            )

                ax.set_title(
                    f"EMG Channel {ch_num}", fontsize=11, fontweight="bold"
                )
                ax.set_ylabel("Amplitude")
                ax.legend(loc="upper right")
                ax.grid(True, linestyle=":", alpha=0.5)

            axes[-1].set_xlabel("Elapsed Time (ms)")
            plt.suptitle(
                f"Trial {trial_id} Multi-Channel EMG Analysis{gesture_info} (Sorted Timeline)",
                fontsize=14,
                fontweight="bold",
            )
            plt.tight_layout()
            os.makedirs(TRIALS_DIR, exist_ok=True)
            fig_filename = os.path.join(TRIALS_DIR, f"trial_{trial_id}.png")
            plt.savefig(fig_filename, dpi=120)
            print(f"[+] Trial plot saved: {fig_filename}")
            plt.show()
            plt.close("all")

    except Exception as exc:
        print(f"[!] Warning: Could not display plot for Trial {trial_id}: {exc}")
        plt.close("all")


# ==========================================================
# RECORD ONE TRIAL
# ==========================================================

def record_session(trial_id):
    print("\n======================================")
    print(f"         PREPARING TRIAL {trial_id}")
    print("======================================")

    person_id = input("Enter Person_ID: ").strip()
    if not person_id:
        print("Person_ID cannot be empty.")
        return False

    gesture_options = {
        "1": "FIST",
        "2": "FIRST_FINGER",
        "3": "SECOND_FINGER",
        "4": "THIRD_FINGER",
        "5": "FOURTH_FINGER",
    }
    print(
        "Select gesture: "
        "[1] FIST | [2] FIRST_FINGER | [3] SECOND_FINGER | "
        "[4] THIRD_FINGER | [5] FOURTH_FINGER"
    )
    gesture_choice = input("Gesture [1-5, default 1]: ").strip() or "1"
    if gesture_choice not in gesture_options:
        print("Invalid gesture selection.")
        return False
    active_gesture = gesture_options[gesture_choice]
    print(f"[+] Selected gesture: {active_gesture}")

    mode = input(
        "Trial type [1] Sustained Hold | [2] Quick Tap: "
    ).strip()

    gesture_type = "QUICK" if mode == "2" else "SUSTAINED"

    # Connect to ESP32
    try:
        ser = serial.Serial(PORT, BAUD, timeout=0.02)
        time.sleep(2)
        ser.reset_input_buffer()
        print(f"[+] Connected to {PORT} at {BAUD} baud.")
    except Exception as exc:
        print(f"[-] Serial connection failed: {exc}")
        available = [p.device for p in list_ports.comports()]
        if available:
            print("    Available ports:", ", ".join(available))
        return False

    rows = []
    rows_lock = threading.Lock()
    state_lock = threading.Lock()

    events = queue.Queue()
    keyboard_stop = threading.Event()

    state = {
        "started": False,
        "recording": True,
        "phase": "REST",
        "label": 0,
        "person_id": person_id,
        "trial_id": trial_id,
        "gesture_type": gesture_type,
    }

    stats = {
        "received_packets": 0,
        "recorded_packets": 0,
        "missing_packets": 0,
        "crc_errors": 0,
        "pre_crc_errors": 0,
        "esp32_missed_deadlines": 0,
        "esp32_tx_overflows": 0,
        "imu_found": False,
        "imu_updates": 0,
        "dt_count": 0,
        "dt_sum_us": 0,
        "dt_min_us": None,
        "dt_max_us": None,
        "reader_error": None,
    }

    reader_thread = threading.Thread(
        target=serial_reader,
        args=(ser, events, state, state_lock, rows, rows_lock, stats),
        daemon=True,
    )

    keyboard_thread = threading.Thread(
        target=keyboard_worker,
        args=(events, keyboard_stop),
        daemon=True,
    )

    reader_thread.start()
    keyboard_thread.start()

    print("\n========== CONTROLS ==========")
    print("ENTER: Start recording in REST")
    print(f"ENTER: Toggle REST / {active_gesture}")
    print("q + ENTER: Stop recording")
    print("==============================")

    should_save = False

    try:
        while True:
            try:
                event = events.get(timeout=0.1)
            except queue.Empty:
                continue

            if isinstance(event, dict):
                (
                    count,
                    rate_hz,
                    missing,
                    crc_err,
                    esp_miss,
                    esp_ovf,
                    imu_ok,
                ) = event["status"]

                imu_str = "OK" if imu_ok else "NOT FOUND"
                print(
                    f"\rRecorded: {count} | Rate: {rate_hz:.1f} Hz | "
                    f"Missing: {missing} | CRC err: {crc_err} | "
                    f"ESP32 miss/ovf: {esp_miss}/{esp_ovf} | IMU: {imu_str}",
                    end="",
                    flush=True,
                )
                continue

            if event == "q":
                with state_lock:
                    if state["started"]:
                        should_save = True
                break

            if event == "enter":
                with state_lock:
                    if not state["started"]:
                        state["started"] = True
                        state["phase"] = "REST"
                        state["label"] = 0
                        print("\n>>> RECORDING STARTED: REST (0)")
                    elif state["label"] == 0:
                        state["phase"] = active_gesture
                        state["label"] = 1
                        print(f"\n>>> {active_gesture} ACTIVATION (1)")
                    else:
                        state["phase"] = "REST"
                        state["label"] = 0
                        print("\n>>> REST (0)")

    except KeyboardInterrupt:
        with state_lock:
            should_save = state["started"]

    finally:
        with state_lock:
            state["recording"] = False

        keyboard_stop.set()
        reader_thread.join(timeout=3)
        ser.close()
        print("\n")

    if not should_save:
        print("No trial was recorded.")
        return False

    with rows_lock:
        records = list(rows)

    if len(records) < 10:
        print(
            f"[-] Insufficient samples ({len(records)} recorded, "
            f"{stats['received_packets']} total valid packets received, "
            f"{stats['crc_errors'] + stats['pre_crc_errors']} CRC/resync errors). "
            "Trial not uploaded."
        )
        return False

    rest_count = sum(row["Label"] == 0 for row in records)
    active_count = sum(row["Label"] == 1 for row in records)

    first_ts = records[0]["ESP32_Timestamp_us"]
    last_ts = records[-1]["ESP32_Timestamp_us"]
    duration_us = (last_ts - first_ts) & 0xFFFFFFFF
    duration_s = duration_us / 1_000_000.0

    measured_emg_rate = (
        (len(records) - 1) / duration_s if duration_s > 0 else 0.0
    )
    measured_imu_rate = (
        stats["imu_updates"] / duration_s if duration_s > 0 else 0.0
    )
    mean_dt_us = (
        stats["dt_sum_us"] / stats["dt_count"]
        if stats["dt_count"] > 0
        else None
    )
    total_expected = len(records) + stats["missing_packets"]
    loss_pct = (
        (stats["missing_packets"] / total_expected) * 100.0
        if total_expected > 0
        else 0.0
    )

    diagnostics = {
        "trial_id": trial_id,
        "person_id": person_id,
        "gesture_type": gesture_type,
        "active_gesture": active_gesture,
        "packet_size_bytes": PACKET_SIZE,
        "baud_rate": BAUD,
        "total_samples": len(records),
        "rest_samples": rest_count,
        "active_samples": active_count,
        "duration_s": round(duration_s, 4),
        "measured_emg_rate_hz": round(measured_emg_rate, 2),
        "measured_imu_rate_hz": round(measured_imu_rate, 2),
        "imu_found": stats["imu_found"],
        "imu_updates": stats["imu_updates"],
        "dt_mean_us": round(mean_dt_us, 2) if mean_dt_us is not None else None,
        "dt_min_us": stats["dt_min_us"],
        "dt_max_us": stats["dt_max_us"],
        "missing_packets": stats["missing_packets"],
        "packet_loss_pct": round(loss_pct, 4),
        "crc_errors": stats["crc_errors"],
        "esp32_missed_deadlines": stats["esp32_missed_deadlines"],
        "esp32_tx_overflows": stats["esp32_tx_overflows"],
        "reader_error": stats["reader_error"],
    }

    print("\n========== TRIAL SUMMARY ==========")
    print(f"Duration:                {duration_s:.3f} s")
    print(f"Total samples:           {len(records)}")
    print(f"REST / {active_gesture} samples:     {rest_count} / {active_count}")
    print(f"Measured EMG rate:       {measured_emg_rate:.2f} Hz (target {TARGET_SAMPLE_RATE} Hz)")
    if mean_dt_us is not None:
        print(
            f"EMG interval (dt):       mean={mean_dt_us:.1f} us, "
            f"min={stats['dt_min_us']} us, max={stats['dt_max_us']} us"
        )
    print(
        f"MPU6050 IMU:             {'CONNECTED' if stats['imu_found'] else 'NOT FOUND'} "
        f"({stats['imu_updates']} updates, {measured_imu_rate:.2f} Hz)"
    )
    print(f"Missing packets:         {stats['missing_packets']} ({loss_pct:.4f}%)")
    print(f"CRC errors:              {stats['crc_errors']}")
    print(f"ESP32 missed deadlines:  {stats['esp32_missed_deadlines']}")
    print(f"ESP32 TX overflows:      {stats['esp32_tx_overflows']}")

    if stats["reader_error"]:
        print("Reader error:", stats["reader_error"])

    local_filename = save_trial(records, trial_id, diagnostics)

    # Instantly plot the sample that was just recorded
    plot_trial(records, trial_id, active_gesture)

    # Upload to Google Sheets
    if UPLOAD_TO_GOOGLE_SHEETS:
        print("\nUploading data to Google Sheets...")
        try:
            uploaded = upload_in_batches(records, batch_size=5000)
            print(f"[+] Google Sheets upload successful: {uploaded} rows.")
        except Exception as exc:
            print("[-] Google Sheets upload failed:")
            print(exc)
            print("[!] Local files are preserved:", local_filename, MASTER_FILE)
    else:
        print("\n[i] Google Sheets upload disabled: saved locally to CSV.")

    answer = input("\nRecord another trial? (y/n): ").strip().lower()
    return answer == "y"


# ==========================================================
# MAIN PROGRAM
# ==========================================================

def main():
    print("\n")
    print("================================================")
    print("       EMG + MPU6050 WRISTBAND RECORDER")
    print("================================================")

    print("Port:", PORT)
    print("Target EMG sampling rate:", TARGET_SAMPLE_RATE, "Hz")
    print("Serial baud:", BAUD)
    print("Packet size:", PACKET_SIZE, "bytes (with CRC-16)")
    print("EMG channels: 3 (GPIO 34, 35, 32)")
    print("IMU channels: 6 (MPU6050 @ 100 Hz)")

    if UPLOAD_TO_GOOGLE_SHEETS:
        print("\nChecking Google Sheets endpoint...")
        online, message = check_google_endpoint()

        if online:
            print("[+] Google Sheets ONLINE")
        else:
            print("[!] Google Sheets unavailable:", message)
            print("[!] Local recording will still work.")
    else:
        print("\n[i] Local mode active: Google Sheets upload is disabled.")

    suggested_id = get_next_trial_id()
    print(f"\nNext suggested Trial_ID: {suggested_id}")

    while True:
        answer = input(
            f"Enter starting Trial_ID [ENTER for {suggested_id}]: "
        ).strip()

        if not answer:
            next_trial_id = suggested_id
            break

        try:
            next_trial_id = int(answer)
            if next_trial_id < 0:
                raise ValueError
            break
        except ValueError:
            print("Enter a valid non-negative integer.")

    while True:
        again = record_session(next_trial_id)
        next_trial_id += 1
        if not again:
            break

    print("\nAll recording sessions completed.")


if __name__ == "__main__":
    main()
