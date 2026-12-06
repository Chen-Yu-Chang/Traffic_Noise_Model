"""Dump the Jetson's local SQLite outbox to one CSV per table.

Useful in local-only mode, or as a backup copy of everything recorded.

    python scripts/export_local_csv.py --db data/local.db --out data/export
"""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="data/local.db")
ap.add_argument("--out", default="data/export")
args = ap.parse_args()

conn = sqlite3.connect(args.db)
rows_by_table = defaultdict(list)
for table, payload in conn.execute("SELECT table_name, payload FROM outbox ORDER BY id"):
    rows_by_table[table].append(json.loads(payload))

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for table, rows in rows_by_table.items():
    if table == "sessions":   # later rows (with ended_at) replace earlier ones
        rows = list({r["session_id"]: r for r in rows}.values())
    cols = sorted({k for r in rows for k in r})
    with open(out / f"{table}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{table}: {len(rows)} rows -> {out / (table + '.csv')}")
