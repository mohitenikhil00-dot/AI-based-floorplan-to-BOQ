import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "floorplan_boq.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS boq_projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_name TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                plot_area_sqft REAL NOT NULL,
                wall_height_ft REAL NOT NULL,
                currency_symbol TEXT NOT NULL DEFAULT '₹',
                floorplan_data_uri TEXT NOT NULL,
                extracted_json TEXT NOT NULL,
                boq_items_json TEXT NOT NULL,
                subtotal REAL NOT NULL,
                contingency_pct REAL NOT NULL,
                contingency_amount REAL NOT NULL,
                grand_total REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_boq_project(
    project_name: str,
    source_filename: str,
    plot_area_sqft: float,
    wall_height_ft: float,
    currency_symbol: str,
    floorplan_data_uri: str,
    extracted: Dict[str, Any],
    boq_items: List[Dict[str, Any]],
    subtotal: float,
    contingency_pct: float,
    contingency_amount: float,
    grand_total: float,
) -> Dict[str, Any]:
    init_db()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO boq_projects (
                project_name, source_filename, plot_area_sqft, wall_height_ft,
                currency_symbol, floorplan_data_uri, extracted_json, boq_items_json,
                subtotal, contingency_pct, contingency_amount, grand_total
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_name,
                source_filename,
                plot_area_sqft,
                wall_height_ft,
                currency_symbol,
                floorplan_data_uri,
                json.dumps(extracted),
                json.dumps(boq_items),
                subtotal,
                contingency_pct,
                contingency_amount,
                grand_total,
            ),
        )
        project_id = cur.lastrowid
        conn.commit()

    return get_boq_project(project_id)  # type: ignore[return-value]


def list_boq_projects() -> List[Dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, project_name, source_filename, plot_area_sqft, wall_height_ft,
                   currency_symbol, subtotal, contingency_pct, contingency_amount,
                   grand_total, created_at
            FROM boq_projects
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_boq_project(project_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        r = conn.execute("SELECT * FROM boq_projects WHERE id = ?", (project_id,)).fetchone()
    if not r:
        return None
    return {
        "id": r["id"],
        "project_name": r["project_name"],
        "source_filename": r["source_filename"],
        "plot_area_sqft": r["plot_area_sqft"],
        "wall_height_ft": r["wall_height_ft"],
        "currency_symbol": r["currency_symbol"],
        "floorplan_data_uri": r["floorplan_data_uri"],
        "extracted": json.loads(r["extracted_json"]),
        "boq_items": json.loads(r["boq_items_json"]),
        "subtotal": r["subtotal"],
        "contingency_pct": r["contingency_pct"],
        "contingency_amount": r["contingency_amount"],
        "grand_total": r["grand_total"],
        "created_at": r["created_at"],
    }


def update_boq_project_items(
    project_id: int,
    boq_items: List[Dict[str, Any]],
    subtotal: float,
    contingency_pct: float,
    contingency_amount: float,
    grand_total: float,
) -> Optional[Dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE boq_projects
            SET boq_items_json = ?, subtotal = ?, contingency_pct = ?,
                contingency_amount = ?, grand_total = ?
            WHERE id = ?
            """,
            (
                json.dumps(boq_items),
                subtotal,
                contingency_pct,
                contingency_amount,
                grand_total,
                project_id,
            ),
        )
        conn.commit()
    return get_boq_project(project_id)