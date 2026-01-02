"""
Convert old new_rows.csv to new format with status_codec, status_resolution, status_level, status_bitrate columns.
Reads the old CSV and writes a new one with the parsed encoding parameters.
"""

import csv
import re
from pathlib import Path

# Paths
ROOT = Path(__file__).parent
OLD_CSV = ROOT / "data" / "new_rows_BU.csv"
NEW_CSV = ROOT / "data" / "new_rows_converted.csv"

OLD_COLUMNS = [
    "id",
    "created_at",
    "vmaf_score",
    "final_score",
    "accumulate_score",
    "applied_multiplier",
    "status",
    "compression_rate",
    "vmaf_threshold",
    "task_url",
    "processed_url",
]

NEW_COLUMNS = [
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


def convert_csv():
    """Read old CSV and write new CSV with parsed status columns."""
    if not OLD_CSV.exists():
        print(f"Error: {OLD_CSV} not found")
        return

    print(f"Reading from: {OLD_CSV}")
    rows_read = 0
    rows_written = 0

    try:
        with OLD_CSV.open("r", newline="", encoding="utf-8") as infile:
            reader = csv.DictReader(infile)
            
            with NEW_CSV.open("w", newline="", encoding="utf-8") as outfile:
                writer = csv.DictWriter(outfile, fieldnames=NEW_COLUMNS)
                writer.writeheader()
                
                for row in reader:
                    rows_read += 1
                    
                    # Create new row with all old columns
                    new_row = {col: row.get(col, "") for col in OLD_COLUMNS}
                    
                    # Parse status and add new columns
                    status_fields = parse_status_fields(row.get("status", ""))
                    new_row.update(status_fields)
                    
                    writer.writerow(new_row)
                    rows_written += 1
                    
                    if rows_written % 50 == 0:
                        print(f"  Converted {rows_written} rows...")

        print(f"\n✓ Conversion complete!")
        print(f"  Rows read: {rows_read}")
        print(f"  Rows written: {rows_written}")
        print(f"  Output: {NEW_CSV}")
        print(f"\nTo use the new file:")
        print(f"  1. Backup the old file: mv {OLD_CSV} {OLD_CSV}.backup")
        print(f"  2. Replace it: mv {NEW_CSV} {OLD_CSV}")
        
    except Exception as e:
        print(f"Error during conversion: {e}")


if __name__ == "__main__":
    convert_csv()
