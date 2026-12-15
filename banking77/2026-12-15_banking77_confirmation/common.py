"""Paths and integrity checks for the official-test experiment."""
import csv
import hashlib
import json
import os
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "2026-12-15_banking77_development"
sys.path.insert(0, str(PILOT))
OUT = ROOT / "results"
INPUT = ROOT / "inputs"
SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data/test.csv"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
SNAPSHOT = Path(os.environ.get("BANKING77_ENCODER", Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / REVISION))
FAMILIES = ("card_payments", "cash_withdrawals", "transfers")
LOADS = ("primary_75", "natural", "stress_100")
ARMS = ("frozen", "ordinary", "fixed", "dynamic")
DESIGNS = ("separately_tuned", "matched_strength")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def uid_for(text):
    key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(key.encode()).hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, obj, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def check_lock():
    digest = (ROOT / "LOCK.sha256").read_text().split()[0]
    assert sha(ROOT / "LOCK.json") == digest
    lock = read_json(ROOT / "LOCK.json")
    for group, base in (("analysis", ROOT), ("development", PILOT), ("encoder", SNAPSHOT)):
        for name, expected in lock[group].items():
            if sha(base / name) != expected:
                raise ValueError(f"{group}/{name} differs from the pre-access lock")
    return digest

