import os
import sys
import glob
import json
import time
import re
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

PROGRESS_FILE = "push_51_to_90_progress.json"

def check_endpoint():
    print("[*] Testing Google Apps Script endpoint...")
    req = urllib.request.Request(
        GOOGLE_SCRIPT_URL,
        data=json.dumps([{"_test_ping": True}]).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                if not res.get("success"):
                    raise RuntimeError(f"Endpoint test failed: {res}")
            print("[+] Endpoint test successful! Google Sheet is connected.")
            return
        except Exception as e:
            print(f"[!] Endpoint ping attempt {attempt}/4 failed ({e}), retrying in 3s...")
            time.sleep(3)
    raise RuntimeError("Could not connect to Google Apps Script endpoint after 4 attempts.")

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
                err = res.get("error", "Apps Script reported failure")
                raise RuntimeError(err)
            return res
        except Exception as exc:
            err_str = str(exc)
            if "20000000 cells" in err_str:
                raise
            print(f"    [!] Attempt {attempt}/{max_retries} failed: {exc}")
            if attempt == max_retries:
                raise
            time.sleep(attempt * 2)

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE) as fp:
                return json.load(fp)
        except Exception:
            pass
    return {"completed_files": [], "current_file": None, "current_offset": 0, "total_rows_uploaded": 0}

def save_progress(progress):
    with open(PROGRESS_FILE, "w") as fp:
        json.dump(progress, fp, indent=2)

def upload_trial_file(csv_path, start_offset=0, batch_size=2500):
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
    total_rows = len(records)
    trial_id = records[0]["Trial_ID"] if records else "unknown"
    print(f"[*] Trial ID: {trial_id} | Total Rows: {total_rows} (Starting at index {start_offset})")
    
    uploaded_in_file = 0
    progress = load_progress()
    
    for start in range(start_offset, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = records[start:end]
        print(f"  --> Uploading rows {start + 1} to {end} ({len(batch)} rows)...", end="", flush=True)
        t0 = time.time()
        res = send_batch_with_retry(batch)
        dt = time.time() - t0
        rows_added = res.get("rowsAdded", len(batch))
        uploaded_in_file += rows_added
        print(f" Done in {dt:.1f}s (Batch rows: {rows_added})")
        
        progress["current_file"] = csv_path
        progress["current_offset"] = end
        progress["total_rows_uploaded"] += rows_added
        save_progress(progress)
        
        time.sleep(0.5)
        
    print(f"[✔] Successfully committed {uploaded_in_file} rows for {csv_path} (Trial {trial_id}).")
    progress["completed_files"].append(csv_path)
    progress["current_file"] = None
    progress["current_offset"] = 0
    save_progress(progress)
    return uploaded_in_file

def main():
    check_endpoint()
    
    raw_files = glob.glob("new new sample/trial_*.csv")
    def extract_num(f):
        m = re.search(r"trial_(\d+)\.csv$", f)
        return int(m.group(1)) if m else -1
        
    # Strictly filter trials from 51 to 90
    files = [f for f in raw_files if 51 <= extract_num(f) <= 90]
    files = sorted(files, key=extract_num)
    
    if not files:
        print("[-] No trial CSVs found between 51 and 90 in 'new new sample/'")
        sys.exit(1)
        
    progress = load_progress()
    completed = set(progress.get("completed_files", []))
    
    remaining_files = [f for f in files if f not in completed]
    print(f"[*] Found {len(files)} target trial CSVs (51 to 90).")
    print(f"[*] Already completed: {len(completed)}. Remaining to push: {len(remaining_files)}.")
    
    grand_total = 0
    start_time = time.time()
    
    for idx, f in enumerate(remaining_files, 1):
        offset = 0
        if f == progress.get("current_file"):
            offset = progress.get("current_offset", 0)
            print(f"[*] Resuming {f} from row offset {offset}...")
            
        tid = extract_num(f)
        print(f"\n>>> [{idx}/{len(remaining_files)}] Starting Trial {tid}: {f}...")
        try:
            uploaded = upload_trial_file(f, start_offset=offset, batch_size=2500)
            grand_total += uploaded
        except RuntimeError as exc:
            if "20000000 cells" in str(exc):
                print(f"\n[!] ALERT: Google Sheets reached the 20,000,000 cells limit while uploading {f}!")
                print(f"[!] Progress saved in {PROGRESS_FILE}.")
                sys.exit(2)
            else:
                raise
        time.sleep(1)
        
    elapsed = time.time() - start_time
    print(f"\n==================================================")
    print(f"🎉 ALL TRIALS 51 TO 90 PUSHED TO GOOGLE SHEET SUCCESSFULLY!")
    print(f"Total Rows Uploaded: {grand_total:,}")
    print(f"Total Time: {elapsed / 60:.2f} minutes")
    print(f"Google Sheet: https://docs.google.com/spreadsheets/d/1CZfruatHViGm4zaypBKsDIpvfjoRmB6eDWa49H7dGN0/edit?usp=sharing")
    print(f"==================================================")

if __name__ == "__main__":
    main()
