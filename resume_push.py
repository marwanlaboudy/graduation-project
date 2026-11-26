import os
import sys
import glob
import json
import time
import urllib.request
import urllib.error
import pandas as pd

GOOGLE_SCRIPT_URL = (
    "https://script.google.com/macros/s/"
    "AKfycbyt6pNPfMxnHiz5Luosd8oFrZiklucMLHdayXJ2gUXPsP6RdlAp-HViLdwX-3ieBrOSfg/exec"
)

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

def check_endpoint():
    print("[*] Testing Google Apps Script endpoint...")
    req = urllib.request.Request(
        GOOGLE_SCRIPT_URL,
        data=json.dumps([{"_test_ping": True}]).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        if not res.get("success"):
            raise RuntimeError(f"Endpoint test failed: {res}")
    print("[+] Endpoint test successful! Google Sheet is connected.")

def send_batch_with_retry(batch, max_retries=5, timeout=90):
    body = json.dumps(batch).encode("utf-8")
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                GOOGLE_SCRIPT_URL,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_text = resp.read().decode("utf-8", errors="replace")
            res = json.loads(res_text)
            if not res.get("success", False):
                raise RuntimeError(res.get("error", "Apps Script reported failure"))
            return res
        except Exception as exc:
            print(f"    [!] Attempt {attempt}/{max_retries} failed: {exc}")
            if attempt == max_retries:
                raise
            time.sleep(attempt * 2)

def upload_rows(records, trial_label, start_offset=0, batch_size=2000):
    total_rows = len(records)
    print(f"[*] Total Rows: {total_rows} (Starting from row index {start_offset})")
    
    total_uploaded = 0
    for start in range(start_offset, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = records[start:end]
        print(f"  --> Uploading rows {start + 1} to {end} ({len(batch)} rows)...", end="", flush=True)
        t0 = time.time()
        res = send_batch_with_retry(batch)
        dt = time.time() - t0
        rows_added = res.get("rowsAdded", len(batch))
        total_uploaded += rows_added
        print(f" Done in {dt:.1f}s (Total uploaded so far: {total_uploaded}/{total_rows - start_offset})")
        time.sleep(0.5)
        
    print(f"[✔] Successfully committed {total_uploaded} rows for {trial_label}.")
    return total_uploaded

def process_file(csv_path, start_offset=0, batch_size=2000):
    print(f"\n==================================================")
    print(f"Processing: {csv_path}")
    print(f"==================================================")
    df = pd.read_csv(csv_path)
    for col in HEADERS:
        if col not in df.columns:
            df[col] = ""
    df = df[HEADERS]
    
    df["Elapsed_ms"] = df["Elapsed_ms"].astype(float)
    df["Person_ID"] = df["Person_ID"].astype(int)
    df["Trial_ID"] = df["Trial_ID"].astype(int)
    df["Label"] = df["Label"].astype(int)
    df["Raw_EMG1"] = df["Raw_EMG1"].astype(int)
    df["Raw_EMG2"] = df["Raw_EMG2"].astype(int)
    df["Raw_EMG3"] = df["Raw_EMG3"].astype(int)
    df["AX"] = df["AX"].astype(float)
    df["AY"] = df["AY"].astype(float)
    df["AZ"] = df["AZ"].astype(float)
    df["GX"] = df["GX"].astype(float)
    df["GY"] = df["GY"].astype(float)
    df["GZ"] = df["GZ"].astype(float)
    df["Sequence"] = df["Sequence"].astype(int)
    df["ESP32_Timestamp_us"] = df["ESP32_Timestamp_us"].astype(int)
    
    records = df.fillna("").to_dict(orient="records")
    return upload_rows(records, csv_path, start_offset=start_offset, batch_size=batch_size)

def main():
    check_endpoint()
    
    # Remaining tasks:
    # 1. trial_34.csv from row 13000 (12501-13000 was uploaded)
    # 2. trial_35.csv from row 0
    # 3. trial_36.csv from row 0
    # 4. trial_37.csv from row 0
    queue = [
        ("newSamples/trial_34.csv", 13000),
        ("newSamples/trial_35.csv", 0),
        ("newSamples/trial_36.csv", 0),
        ("newSamples/trial_37.csv", 0),
    ]
    
    start_time = time.time()
    total_committed = 0
    for idx, (path, offset) in enumerate(queue, 1):
        print(f"\n>>> [{idx}/{len(queue)}] Resuming {path} (offset={offset})...")
        uploaded = process_file(path, start_offset=offset, batch_size=2000)
        total_committed += uploaded
        time.sleep(1)
        
    elapsed = time.time() - start_time
    print(f"\n==================================================")
    print(f"🎉 ALL REMAINING CSVs PUSHED TO GOOGLE SHEET SUCCESSFULLY!")
    print(f"Total Rows Uploaded: {total_committed}")
    print(f"Total Time: {elapsed / 60:.2f} minutes")
    print(f"==================================================")

if __name__ == "__main__":
    main()
