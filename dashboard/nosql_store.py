"""
nosql_store.py — NoSQL Document Store for Smart Forest Fire Detection
Stores sensor telemetry (`readings` collection) and fire events (`alerts` collection)
as NoSQL JSON documents.

Supports:
  1. MongoDB / MongoDB Atlas (if a `mongodb://` or `mongodb+srv://` URI is provided and `pymongo` is installed)
  2. TinyDB local NoSQL document database (`dashboard/fire_watch_nosql.json`)
  3. Zero-dependency JSON document fallback (if TinyDB is not installed yet)
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "fire_watch_nosql.json"


class NoSQLStore:
    def __init__(self, mongo_uri: str = ""):
        self.mongo_uri = mongo_uri.strip()
        self.mongo_error = ""
        self.backend = "JSON Document Store (Local NoSQL)"
        self._mongo_db = None
        self._tinydb = None

        if self.mongo_uri:
            try:
                from pymongo import MongoClient
                client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=4000)
                client.admin.command("ping")
                self._mongo_db = client["forest_fire_iot"]
                self.backend = "MongoDB (Cloud/Local NoSQL)"
                return
            except Exception as e:
                self.mongo_error = str(e)
        else:
            self.mongo_error = ""

        try:
            from tinydb import TinyDB
            self._ensure_tinydb_format()
            self._tinydb = TinyDB(DB_PATH)
            self.backend = "TinyDB (Local NoSQL)"
        except ImportError:
            self._tinydb = None
            if not DB_PATH.exists():
                DB_PATH.write_text(json.dumps({"readings": [], "alerts": []}, indent=2), encoding="utf-8")

    # ---- internal helpers for JSON / TinyDB compatibility ----
    def _ensure_tinydb_format(self) -> None:
        """Convert legacy list-based JSON tables to TinyDB's {doc_id: doc} dict format."""
        if not DB_PATH.exists():
            return
        try:
            data = json.loads(DB_PATH.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        changed = False
        for tbl in ("readings", "alerts"):
            if isinstance(data.get(tbl), list):
                data[tbl] = {str(i): doc for i, doc in enumerate(data[tbl], start=1)}
                changed = True
        if changed:
            DB_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load_json(self) -> Dict[str, List[Dict[str, Any]]]:
        try:
            data = json.loads(DB_PATH.read_text(encoding="utf-8"))
            if "readings" in data and "alerts" in data:
                readings = list(data["readings"].values()) if isinstance(data["readings"], dict) else data["readings"]
                alerts = list(data["alerts"].values()) if isinstance(data["alerts"], dict) else data["alerts"]
                return {"readings": readings, "alerts": alerts}
        except Exception:
            pass
        return {"readings": [], "alerts": []}

    def _save_json(self, data: Dict[str, List[Dict[str, Any]]]) -> None:
        DB_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # ---- public API ----
    def save_dataframe(self, df: pd.DataFrame, node_name: str, lat: float, lon: float, source: str) -> Tuple[int, int]:
        """Insert new readings (deduplicated by node + timestamp) and High/Critical alerts.
        Returns (new_readings_inserted, new_alerts_inserted).
        """
        if df.empty:
            return 0, 0

        docs: List[Dict[str, Any]] = []
        alert_docs: List[Dict[str, Any]] = []
        saved_at = datetime.now().isoformat(timespec="seconds")

        for _, row in df.iterrows():
            ts = pd.to_datetime(row["Time"]).isoformat()
            doc_id = f"{node_name}|{ts}"
            doc = {
                "_doc_id": doc_id,
                "node": node_name,
                "location": {"lat": float(lat), "lon": float(lon)},
                "timestamp": ts,
                "source": source,
                "sensors": {
                    "temperature_c": None if pd.isna(row["Temp"]) else float(row["Temp"]),
                    "humidity_pct": None if pd.isna(row["Humidity"]) else float(row["Humidity"]),
                    "smoke_rel": None if pd.isna(row["Smoke"]) else float(row["Smoke"]),
                    "temp_rise_c_min": None if pd.isna(row["Rise"]) else float(row["Rise"]),
                    "flame": bool(row["Flame"]),
                },
                "ml": {
                    "fire_probability": None if pd.isna(row["MLProb"]) else float(row["MLProb"]),
                    "model": "LogisticRegression_Pakistan_2012_2026",
                },
                "risk": {
                    "score": None if pd.isna(row["Score"]) else float(row["Score"]),
                    "level": int(row["Level"]) if pd.notna(row["Level"]) else 0,
                },
                "saved_at": saved_at,
            }
            docs.append(doc)
            if doc["risk"]["level"] >= 2:
                alert_docs.append({
                    "_doc_id": doc_id,
                    "node": node_name,
                    "timestamp": ts,
                    "severity": "CRITICAL" if doc["risk"]["level"] == 3 else "HIGH",
                    "score": doc["risk"]["score"],
                    "sensors": doc["sensors"],
                    "ml_probability": doc["ml"]["fire_probability"],
                    "saved_at": saved_at,
                })

        if self._mongo_db is not None:
            new_r, new_a = 0, 0
            r_col = self._mongo_db["readings"]
            a_col = self._mongo_db["alerts"]
            for d in docs:
                res = r_col.update_one({"_doc_id": d["_doc_id"]}, {"$setOnInsert": d}, upsert=True)
                if res.upserted_id is not None:
                    new_r += 1
            for a in alert_docs:
                res = a_col.update_one({"_doc_id": a["_doc_id"]}, {"$setOnInsert": a}, upsert=True)
                if res.upserted_id is not None:
                    new_a += 1
            return new_r, new_a

        if self._tinydb is not None:
            from tinydb import Query
            q = Query()
            r_tbl = self._tinydb.table("readings")
            a_tbl = self._tinydb.table("alerts")
            existing_r = {x.get("_doc_id") for x in r_tbl.all()}
            existing_a = {x.get("_doc_id") for x in a_tbl.all()}
            new_r_docs = [d for d in docs if d["_doc_id"] not in existing_r]
            new_a_docs = [a for a in alert_docs if a["_doc_id"] not in existing_a]
            if new_r_docs:
                r_tbl.insert_multiple(new_r_docs)
            if new_a_docs:
                a_tbl.insert_multiple(new_a_docs)
            return len(new_r_docs), len(new_a_docs)

        # Fallback pure-Python JSON NoSQL file
        data = self._load_json()
        existing_r = {x.get("_doc_id") for x in data["readings"]}
        existing_a = {x.get("_doc_id") for x in data["alerts"]}
        new_r_docs = [d for d in docs if d["_doc_id"] not in existing_r]
        new_a_docs = [a for a in alert_docs if a["_doc_id"] not in existing_a]
        if new_r_docs or new_a_docs:
            data["readings"].extend(new_r_docs)
            data["alerts"].extend(new_a_docs)
            self._save_json(data)
        return len(new_r_docs), len(new_a_docs)

    def get_stats(self) -> Dict[str, Any]:
        if self._mongo_db is not None:
            return {
                "backend": self.backend,
                "readings_count": self._mongo_db["readings"].count_documents({}),
                "alerts_count": self._mongo_db["alerts"].count_documents({}),
                "sample_doc": self._mongo_db["readings"].find_one({}, {"_id": 0}, sort=[("timestamp", -1)]),
                "path_or_uri": "MongoDB (forest_fire_iot)",
            }
        if self._tinydb is not None:
            r_all = self._tinydb.table("readings").all()
            a_all = self._tinydb.table("alerts").all()
            return {
                "backend": self.backend,
                "readings_count": len(r_all),
                "alerts_count": len(a_all),
                "sample_doc": r_all[-1] if r_all else None,
                "path_or_uri": str(DB_PATH),
            }
        data = self._load_json()
        return {
            "backend": self.backend,
            "readings_count": len(data["readings"]),
            "alerts_count": len(data["alerts"]),
            "sample_doc": data["readings"][-1] if data["readings"] else None,
            "path_or_uri": str(DB_PATH),
        }

    def export_json(self) -> str:
        if self._mongo_db is not None:
            payload = {
                "readings": list(self._mongo_db["readings"].find({}, {"_id": 0})),
                "alerts": list(self._mongo_db["alerts"].find({}, {"_id": 0})),
            }
            return json.dumps(payload, indent=2)
        if self._tinydb is not None:
            payload = {
                "readings": self._tinydb.table("readings").all(),
                "alerts": self._tinydb.table("alerts").all(),
            }
            return json.dumps(payload, indent=2)
        return json.dumps(self._load_json(), indent=2)
