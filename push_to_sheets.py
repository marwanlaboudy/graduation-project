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

def upload_csv(csv_path, batch_size=2500):
    print(f"\n==================================================")
    print(f"Processing: {csv_path}")
    print(f"==================================================")
    df = pd.read_csv(csv_path)
    
    # Ensure all expected headers exist
    for col in HEADERS:
        if col not in df.columns:
            df[col] = ""
    df = df[HEADERS]
    
    # Cast known types properly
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
    
    # Fill remaining NaNs (e.g. Clean_EMG*) with empty strings
    records = df.fillna("").to_dict(orient="records")
    total_rows = len(records)
    trial_id = records[0]["Trial_ID"] if records else "unknown"
    print(f"[*] Trial ID: {trial_id} | Total Rows: {total_rows}")
    
    total_uploaded = 0
    for start in range(0, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = records[start:end]
        print(f"  --> Uploading rows {start + 1} to {end} ({len(batch)} rows)...", end="", flush=True)
        t0 = time.time()
        res = send_batch_with_retry(batch)
        dt = time.time() - t0
        rows_added = res.get("rowsAdded", len(batch))
        total_uploaded += rows_added
        print(f" Done in {dt:.1f}s (Total uploaded so far: {total_uploaded}/{total_rows})")
        time.sleep(0.5)
        
    print(f"[✔] Successfully uploaded {csv_path}: {total_uploaded} rows committed to Google Sheet.")
    return total_uploaded

def main():
    check_endpoint()
    
    files = sorted(glob.glob("newSamples/trial_*.csv"))
    if not files:
        print("[-] No trial CSVs found in newSamples/")
        sys.exit(1)
        
    print(f"[*] Found {len(files)} CSV files to push one by one:")
    for f in files:
        print(f"    - {f}")
        
    grand_total = 0
    start_time = time.time()
    for idx, f in enumerate(files, 1):
        print(f"\n>>> [{idx}/{len(files)}] Pushing {f}...")
        uploaded = upload_csv(f, batch_size=2500)
        grand_total += uploaded
        time.sleep(1)
        
    elapsed = time.time() - start_time
    print(f"\n==================================================")
    print(f"🎉 ALL {len(files)} CSVs PUSHED TO GOOGLE SHEET SUCCESSFULLY!")
    print(f"Total Rows Uploaded: {grand_total}")
    print(f"Total Time: {elapsed / 60:.2f} minutes")
    print(f"Google Sheet: https://docs.google.com/spreadsheets/d/1CZfruatHViGm4zaypBKsDIpvfjoRmB6eDWa49H7dGN0/edit?usp=sharing")
    print(f"==================================================")

if __name__ == "__main__":
    main()
