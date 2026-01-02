"""
Fetch new rows from a Supabase table, record selected columns, and optionally download videos.
- Tracks seen IDs locally in seen_ids.json to avoid reprocessing.
- Saves selected columns to data/new_rows.csv (appends on rerun).
- Downloads task and processed videos when URLs are present.
- Validates video files before saving (checks magic bytes and file size).
"""

import csv
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from supabase import Client, create_client

# Video validation
VALID_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm'}
MIN_FILE_SIZE = 1024  # At least 1 KB

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
TABLE_NAME = os.getenv("SUPABASE_TABLE", "users")
START_FROM_ID = int(os.getenv("START_FROM_ID", "0"))

if not SUPABASE_URL or not SUPABASE_KEY:
    print("Error: SUPABASE_URL and Supabase keys must be set in .env")
    exit(1)

if START_FROM_ID > 20:
    print(f"Starting from ID: {START_FROM_ID}")


supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Paths
ROOT = Path(__file__).parent
SEEN_FILE = ROOT / "seen_ids.json"
DATA_DIR = ROOT / "data"
TASK_DIR = ROOT / "task_videos"
PROCESSED_DIR = ROOT / "processed_videos"
CSV_PATH = DATA_DIR / "new_rows.csv"

COLUMNS = [
    "id",
    "created_at",
    "vmaf_score",
    "final_score",
    "accumulate_score",
    "applied_multiplier",
    "status",
    "status_codec",
    "status_resolution",
    "status_level",
    "status_bitrate",
    "compression_rate",
    "vmaf_threshold",
    "task_url",
    "processed_url",
]

for path in (DATA_DIR, TASK_DIR, PROCESSED_DIR):
    path.mkdir(exist_ok=True)


def load_seen_ids() -> set[int]:
    if not SEEN_FILE.exists():
        return set()
    try:
        with SEEN_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return set(int(x) for x in data)
    except Exception:
        return set()


def save_seen_ids(ids: set[int]) -> None:
    with SEEN_FILE.open("w", encoding="utf-8") as f:
        json.dump(sorted(ids), f)


def url_extension(url: str) -> str:
    path = urlparse(url).path
    _, ext = os.path.splitext(path)
    return ext or ".mp4"


def is_valid_video(file_path: Path) -> bool:
    """Validate that the downloaded file is a valid video."""
    if not file_path.exists():
        return False
    
    # Check file size
    file_size = file_path.stat().st_size
    if file_size < MIN_FILE_SIZE:
        print(f"  File too small: {file_path.name} ({file_size} bytes)")
        return False
    
    # Check extension
    ext = file_path.suffix.lower()
    if ext not in VALID_VIDEO_EXTENSIONS:
        print(f"  Invalid extension: {ext}")
        return False
    
    # Check for common video file signatures (magic bytes)
    try:
        with file_path.open('rb') as f:
            header = f.read(12)
    except Exception:
        return False
    
    # MP4, MOV, AVI, MKV magic bytes
    if header[4:8] == b'ftyp':  # MP4/MOV
        return True
    if header.startswith(b'RIFF'):  # AVI/WAV
        return True
    if header.startswith(b'\x1a\x45\xdf\xa3'):  # MKV
        return True
    if header.startswith(b'FLV\x01'):  # FLV
        return True
    if header.startswith(b'\xff\xfb') or header.startswith(b'\xff\xfa'):  # MP3/AAC
        return True
    if header.startswith(b'ID3'):  # MP3 with ID3
        return True
    
    print(f"  Invalid video signature: {header[:8].hex()}")
    return False


def download_file(url: str, dest_dir: Path, base_name: str) -> Path | None:
    if not url:
        return None
    try:
        ext = url_extension(url)
        dest = dest_dir / f"{base_name}{ext}"
        
        print(f"  Downloading: {base_name}")
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        
        return dest
            
    except Exception as e:
        print(f"  Download failed: {e}")
        return None


def validate_and_keep_video(file_path: Path) -> bool:
    """Validate video file. Delete if invalid."""
    if not file_path.exists():
        return False
    
    if is_valid_video(file_path):
        print(f"  ✓ Valid: {file_path.name}")
        return True
    else:
        print(f"  ✗ Invalid video, removing: {file_path.name}")
        file_path.unlink()
        return False


def parse_status_fields(status: str) -> dict[str, str | None]:
    """Extract codec, resolution, level, bitrate from status like:
    "Valid encoding (av1, 3840x2160, , level 12, bitrate 1.990266 Mbps)".
    Returns None values if the pattern does not match.
    """
    empty = {"status_codec": None, "status_resolution": None, "status_level": None, "status_bitrate": None}
    if not status:
        return empty

    pattern = re.compile(
        r"Valid encoding\s*\(\s*"          # Prefix
        r"([^\s,]+)\s*,\s*"                # codec
        r"([0-9]+x[0-9]+)\s*,\s*"           # resolution
        r"[^,]*,\s*"                         # placeholder / unused field
        r"level\s*([0-9.]+)\s*,\s*"        # level
        r"bitrate\s*([0-9.]+)\s*Mbps\s*\)" # bitrate
        , re.IGNORECASE,
    )

    m = pattern.search(status)
    if not m:
        return empty

    codec, resolution, level, bitrate = m.groups()
    return {
        "status_codec": codec,
        "status_resolution": resolution,
        "status_level": level,
        "status_bitrate": f"{float(bitrate):.2f}",
    }


def get_table_columns() -> set[str]:
    """Fetch column names from the Supabase table."""
    try:
        response = supabase.table(TABLE_NAME).select("*").limit(1).execute()
        if response.data:
            return set(response.data[0].keys())
        return set()
    except Exception as e:
        print(f"Warning: Could not fetch table schema: {e}")
        return set()


def validate_columns() -> bool:
    """Check if all required columns exist in the table. Returns False if any are missing."""
    db_columns = get_table_columns()
    
    # Columns that must come from the database
    required_db_columns = {col for col in COLUMNS if col not in ["task_video_path", "processed_video_path"]}
    
    missing = required_db_columns - db_columns
    
    if missing:
        print(f"⚠️  Warning: The following columns are missing from the '{TABLE_NAME}' table:")
        for col in sorted(missing):
            print(f"   - {col}")
        print(f"\nAvailable columns: {sorted(db_columns)}")
        print("\nScript will continue but may have incomplete data.\n")
        return False
    
    return True


def append_rows_to_csv(rows: list[dict]) -> None:
    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_last_id_from_csv() -> int | None:
    """Return the maximum id found in the existing CSV (if any)."""
    if not CSV_PATH.exists():
        return None
    last_id: int | None = None
    try:
        with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    row_id = int(row.get("id", ""))
                except (TypeError, ValueError):
                    continue
                if last_id is None or row_id > last_id:
                    last_id = row_id
    except Exception as e:
        print(f"Warning: Could not read existing CSV for last id: {e}")
    return last_id


def main() -> None:
    seen_ids = load_seen_ids()
    print(f"Seen IDs loaded: {len(seen_ids)}\n")
    
    # Derive effective start id from CSV history and env override
    effective_start_id = START_FROM_ID
    last_csv_id = load_last_id_from_csv()
    if last_csv_id is not None:
        effective_start_id = max(effective_start_id, last_csv_id + 1)
        print(f"Resuming after last CSV id: {last_csv_id} -> start at {effective_start_id}")
    elif START_FROM_ID > 0:
        print(f"Starting from ID: {effective_start_id}")
    
    # Validate that all required columns exist
    validate_columns()

    try:
        query = supabase.table(TABLE_NAME).select("*")
        if effective_start_id > 0:
            query = query.gte("id", effective_start_id)
        response = query.order("id", desc=False).execute()
        print(f"Query returned {len(response.data or [])} rows from database")
    except Exception as e:
        print(f"Query failed: {e}")
        return

    batch_rows = []
    new_in_run = 0
    downloaded = 0

    for row in response.data or []:
        row_id = row.get("id")
        if row_id is None:
            continue
        if row_id in seen_ids:
            print(f"Skipping ID {row_id}: already in seen_ids")
            continue
        if row_id < effective_start_id:
            print(f"Skipping ID {row_id}: below effective_start_id ({effective_start_id})")
            continue

        print(f"Processing ID: {row_id}")
        
        # Build record with non-URL fields
        record = {}
        for col in COLUMNS:
            if col not in ["task_url", "processed_url", "status_codec", "status_resolution", "status_level", "status_bitrate"]:
                record[col] = row.get(col)

        # Derive fields from status (optional - will be None if parsing fails)
        status_fields = parse_status_fields(row.get("status"))
        record.update(status_fields)
        
        task_url = row.get("task_url")
        processed_url = row.get("processed_url")

        # Download both files first
        task_path = download_file(task_url, TASK_DIR, f"{row_id}_task") if task_url else None
        processed_path = download_file(processed_url, PROCESSED_DIR, f"{row_id}_processed") if processed_url else None
        
        # Validate both before keeping
        task_valid = validate_and_keep_video(task_path) if task_path else False
        processed_valid = validate_and_keep_video(processed_path) if processed_path else False
        
        # Update paths based on validation
        task_path = task_path if task_valid else None
        processed_path = processed_path if processed_valid else None
        
        # Add video paths to record using original column names
        record["task_url"] = str(task_path.relative_to(ROOT)) if task_path else ""
        record["processed_url"] = str(processed_path.relative_to(ROOT)) if processed_path else ""
        
        if task_path or processed_path:
            downloaded += 1

        batch_rows.append(record)
        seen_ids.add(row_id)
        new_in_run += 1

        # Flush every 5 records
        if len(batch_rows) >= 5:
            append_rows_to_csv(batch_rows)
            batch_rows.clear()
            save_seen_ids(seen_ids)

    # Flush remainder
    if batch_rows:
        append_rows_to_csv(batch_rows)
        save_seen_ids(seen_ids)

    print(f"\nNew rows processed in this run: {new_in_run}")
    print(f"Valid videos downloaded: {downloaded}")
    if new_in_run:
        print(f"Saved metadata to {CSV_PATH}")
        print(f"Updated seen IDs in {SEEN_FILE}")
    else:
        print("No new rows found.")


if __name__ == "__main__":
    main()
