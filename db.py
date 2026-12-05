"""SQLite helpers: load the CSV into a database and run named queries from a .sql file."""
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"


def build_database(csv_path: str, db_path: str) -> None:
    """Create the schema and bulk-load the CSV into the `transactions` table."""
    with sqlite3.connect(db_path) as con:
        con.executescript((SQL_DIR / "schema.sql").read_text())
        for chunk in pd.read_csv(csv_path, chunksize=50_000):
            chunk.to_sql("transactions", con, if_exists="append", index=False)
        n = con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    print(f"Loaded {n:,} rows into {db_path}")


def load_queries(path: Path = SQL_DIR / "analysis.sql") -> dict:
    """Parse `-- name: xyz` blocks into {name: sql}."""
    text = path.read_text()
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_query(db_path: str, name: str) -> pd.DataFrame:
    sql = load_queries()[name]
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(sql, con)
