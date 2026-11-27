import os
import sys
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
]

PROGRESS_FILE = "push_76_to_90_progress.json"
MASTER_FILE = "new new sample/wristband_master_trials.csv"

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

def send_batch_with_retry(batch, max_retries=10, timeout=120):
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
            time.sleep(min(attempt * 4, 30))

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE) as fp:
                return json.load(fp)
        except Exception:
            pass
    return {"completed_trials": [], "current_trial": None, "current_offset": 0, "total_rows_uploaded": 0}

def save_progress(progress):
    with open(PROGRESS_FILE, "w") as fp:
        json.dump(progress, fp, indent=2)

def upload_trial_data(tid, df_trial, start_offset=0, batch_size=2500):
    print(f"\n==================================================")
    print(f"Processing Trial {tid}")
    print(f"==================================================")
    for col in HEADERS:
        if col not in df_trial.columns:
            df_trial[col] = ""
    df_trial = df_trial[HEADERS].copy()
    
    df_trial["Elapsed_ms"] = df_trial["Elapsed_ms"].astype(float)
    df_trial["Person_ID"] = df_trial["Person_ID"].astype(int)
    df_trial["Trial_ID"] = df_trial["Trial_ID"].astype(int)
    df_trial["Label"] = df_trial["Label"].astype(int)
    df_trial["Raw_EMG1"] = df_trial["Raw_EMG1"].astype(int)
    df_trial["Raw_EMG2"] = df_trial["Raw_EMG2"].astype(int)
    df_trial["Raw_EMG3"] = df_trial["Raw_EMG3"].astype(int)
    
    records = df_trial.fillna("").to_dict(orient="records")
    total_rows = len(records)
    print(f"[*] Trial {tid} | Total Rows: {total_rows} (Starting at index {start_offset})")
    
    uploaded_in_trial = 0
    progress = load_progress()
    
    for start in range(start_offset, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = records[start:end]
        print(f"  --> Uploading rows {start + 1} to {end} ({len(batch)} rows)...", end="", flush=True)
        t0 = time.time()
        res = send_batch_with_retry(batch)
        dt = time.time() - t0
        rows_added = res.get("rowsAdded", len(batch))
        uploaded_in_trial += rows_added
        print(f" Done in {dt:.1f}s (Batch rows: {rows_added})")
        
        progress["current_trial"] = tid
        progress["current_offset"] = end
        progress["total_rows_uploaded"] += rows_added
        save_progress(progress)
        
        time.sleep(0.5)
        
    print(f"[✔] Successfully committed {uploaded_in_trial} rows for Trial {tid}.")
    progress["completed_trials"].append(tid)
    progress["current_trial"] = None
    progress["current_offset"] = 0
    save_progress(progress)
    return uploaded_in_trial

def main():
    check_endpoint()
    
    print(f"[*] Loading master file {MASTER_FILE}...")
    df_master = pd.read_csv(MASTER_FILE, low_memory=False)
    df_master["Trial_ID"] = pd.to_numeric(df_master["Trial_ID"], errors="coerce")
    
    progress = load_progress()
    completed = set(progress.get("completed_trials", []))
    
    target_trials = [t for t in range(76, 91) if t in df_master["Trial_ID"].values]
    remaining_trials = [t for t in target_trials if t not in completed]
    
    print(f"[*] Target trials 76 to 90: {target_trials}")
    print(f"[*] Already completed: {sorted(list(completed))}. Remaining to push: {remaining_trials}")
    
    grand_total = 0
    start_time = time.time()
    
    for idx, tid in enumerate(remaining_trials, 1):
        offset = 0
        if tid == progress.get("current_trial"):
            offset = progress.get("current_offset", 0)
            print(f"[*] Resuming Trial {tid} from row offset {offset}...")
            
        print(f"\n>>> [{idx}/{len(remaining_trials)}] Starting Trial {tid}...")
        df_t = df_master[df_master["Trial_ID"] == tid].copy()
        
        try:
            uploaded = upload_trial_data(tid, df_t, start_offset=offset, batch_size=2500)
            grand_total += uploaded
        except RuntimeError as exc:
            if "20000000 cells" in str(exc):
                print(f"\n[!] ALERT: Google Sheets reached the 20,000,000 cells limit while uploading Trial {tid}!")
                print(f"[!] Progress saved in {PROGRESS_FILE}.")
                sys.exit(2)
            else:
                raise
        time.sleep(1)
        
    elapsed = time.time() - start_time
    print(f"\n==================================================")
    print(f"🎉 ALL REMAINING TRIALS 76 TO 90 PUSHED TO GOOGLE SHEET SUCCESSFULLY!")
    print(f"Total Rows Uploaded in this run: {grand_total:,}")
    print(f"Total Time: {elapsed / 60:.2f} minutes")
    print(f"Google Sheet: https://docs.google.com/spreadsheets/d/1CZfruatHViGm4zaypBKsDIpvfjoRmB6eDWa49H7dGN0/edit?usp=sharing")
    print(f"==================================================")

if __name__ == "__main__":
    main()
