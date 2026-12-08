import base64
import csv
import io
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import pypdfium2 as pdfium
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from backend.database import (
    get_boq_project,
    init_db,
    list_boq_projects,
    save_boq_project,
    update_boq_project_items,
)

load_dotenv()

app = FastAPI(title="AI Floor Plan to BOQ Generator", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
]


class RoomItem(BaseModel):
    room_name: str = Field(description="Identified room or space such as Living Room, Bedroom 1, Kitchen, Bath")
    approx_length_ft: float = Field(description="Estimated length in feet")
    approx_width_ft: float = Field(description="Estimated width in feet")
    approx_area_sqft: float = Field(description="Estimated floor area in sq.ft")
    flooring_type: str = Field(description="Suggested flooring finish such as Vitrified Tile, Anti-skid Tile, Granite")


class BoqLineItemInput(BaseModel):
    item_code: str = Field(description="Short BOQ code like CIV-01, MAS-02, FLR-03, DOR-04, WIN-05, PNT-06, ELE-07, PLB-08")
    trade: str = Field(description="Trade category: Excavation & PCC, Masonry, Plastering, Flooring, Doors & Windows, Painting, Electrical, Plumbing")
    description: str = Field(description="Clear technical description of the BOQ work item")
    unit: str = Field(description="Measurement unit such as sq.ft, cu.ft, nos, lump sum")
    quantity: float = Field(description="Estimated quantity based on floor plan and dimensions")
    unit_rate: float = Field(description="Estimated market unit rate in the selected currency")
    assumptions: str = Field(description="Brief measurement or allowance note from the drawing")


class FloorPlanExtraction(BaseModel):
    building_summary: str = Field(description="Concise summary of layout, room count, circulation, and wet areas")
    estimated_builtup_sqft: float = Field(description="Estimated total built-up area in sq.ft")
    total_doors_nos: int = Field(description="Count of doors visible or inferred on plan")
    total_windows_nos: int = Field(description="Count of windows or ventilators visible on plan")
    rooms: List[RoomItem] = Field(description="List of identified rooms and spaces")
    boq_items: List[BoqLineItemInput] = Field(description="Comprehensive BOQ line items covering civil, finishes, openings, MEP")
    engineering_notes: List[str] = Field(description="Clarifications needed from structural/MEP drawings or site survey")


class RecalculateRequest(BaseModel):
    project_id: int
    contingency_pct: float = Field(ge=0, le=50, default=10.0)
    boq_items: List[dict]


def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing in .env or environment variables.",
        )
    return genai.Client(api_key=api_key)


def file_to_png_bytes(filename: str, raw_bytes: bytes) -> bytes:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        pdf = pdfium.PdfDocument(raw_bytes)
        if len(pdf) == 0:
            raise ValueError("PDF has no pages.")
        page = pdf[0]
        bitmap = page.render(scale=2.0)
        pil_img = bitmap.to_pil()
        out = io.BytesIO()
        pil_img.save(out, format="PNG")
        return out.getvalue()

    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    # Cap very large drawings so upload & vision processing stay fast
    max_side = 2048
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def compute_boq_totals(items: List[dict], contingency_pct: float):
    normalized: List[dict] = []
    subtotal = 0.0
    for idx, item in enumerate(items, start=1):
        qty = max(0.0, float(item.get("quantity", 0.0)))
        rate = max(0.0, float(item.get("unit_rate", 0.0)))
        amount = round(qty * rate, 2)
        subtotal = round(subtotal + amount, 2)
        normalized.append(
            {
                "item_code": str(item.get("item_code") or f"BOQ-{idx:02d}"),
                "trade": str(item.get("trade") or "General"),
                "description": str(item.get("description") or ""),
                "unit": str(item.get("unit") or "sq.ft"),
                "quantity": round(qty, 2),
                "unit_rate": round(rate, 2),
                "amount": amount,
                "assumptions": str(item.get("assumptions") or ""),
            }
        )
    contingency_amount = round(subtotal * (contingency_pct / 100.0), 2)
    grand_total = round(subtotal + contingency_amount, 2)
    return normalized, subtotal, contingency_amount, grand_total


def call_gemini_floorplan_boq(
    client: genai.Client,
    png_bytes: bytes,
    project_name: str,
    plot_area_sqft: float,
    wall_height_ft: float,
    currency_symbol: str,
    notes: str,
) -> FloorPlanExtraction:
    prompt = f"""
You are a senior quantity surveyor and civil estimator.
Inspect the attached floor plan drawing and generate a detailed Bill of Quantities (BOQ).

Project Parameters:
- Project Name: {project_name}
- Reference Plot / Floor Area: {plot_area_sqft} sq.ft
- Clear Wall Height: {wall_height_ft} ft
- Currency Symbol for Unit Rates: {currency_symbol}
- User Notes / Scope: {notes or "Standard residential/commercial construction estimate"}

Instructions:
1. Identify rooms/spaces with approximate length, width, area (sq.ft), and flooring type.
2. Count doors and windows visible on the floor plan.
3. Produce practical BOQ line items across trades (Excavation & PCC, Masonry, Plastering, Flooring, Doors & Windows, Painting, Electrical, Plumbing) using quantities derived from the drawing proportions, {plot_area_sqft} sq.ft reference area, and {wall_height_ft} ft wall height.
4. Set realistic `unit_rate` figures in `{currency_symbol}` (for example if currency is `₹`, use realistic Indian construction rates in INR per sq.ft / cu.ft / nos; if `$`, use realistic USD rates).
5. Include clear measurement assumptions and engineering notes.
"""

    last_error: Optional[Exception] = None
    for model_name in MODEL_CANDIDATES:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "You are an accurate construction quantity surveyor. "
                            "Return strictly valid JSON matching the schema."
                        ),
                        response_mime_type="application/json",
                        response_schema=FloorPlanExtraction,
                        temperature=0.2,
                    ),
                )
                if response.text:
                    return FloorPlanExtraction.model_validate_json(response.text)
            except Exception as exc:
                last_error = exc
                err_msg = str(exc)
                if ("503" in err_msg or "UNAVAILABLE" in err_msg or "429" in err_msg) and attempt == 0:
                    time.sleep(1.5)
                    continue
                break

    raise last_error or RuntimeError("Failed to generate BOQ from Gemini.")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def serve_frontend():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return {"message": "AI Floor Plan to BOQ Generator API is running."}


@app.get("/api/projects")
def get_projects():
    return {"projects": list_boq_projects()}


@app.get("/api/projects/{project_id}")
def get_project_detail(project_id: int):
    proj = get_boq_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"project": proj}


@app.post("/api/generate-boq")
async def generate_boq(
    file: UploadFile = File(...),
    project_name: str = Form("Proposed Floor Plan BOQ"),
    plot_area_sqft: float = Form(1200.0),
    wall_height_ft: float = Form(10.0),
    contingency_pct: float = Form(10.0),
    currency_symbol: str = Form("₹"),
    notes: str = Form(""),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded floor plan file.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        png_bytes = file_to_png_bytes(file.filename, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read floor plan image/PDF: {exc}") from exc

    client = get_genai_client()

    try:
        extracted_obj = call_gemini_floorplan_boq(
            client=client,
            png_bytes=png_bytes,
            project_name=project_name.strip() or "Proposed Floor Plan BOQ",
            plot_area_sqft=max(1.0, plot_area_sqft),
            wall_height_ft=max(5.0, wall_height_ft),
            currency_symbol=currency_symbol.strip() or "₹",
            notes=notes.strip(),
        )
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"detail": f"Gemini BOQ generation error: {str(exc)}"},
        )

    extracted_dict = extracted_obj.model_dump()
    raw_items = [item.model_dump() for item in extracted_obj.boq_items]
    clamped_contingency = max(0.0, min(50.0, contingency_pct))
    norm_items, subtotal, contingency_amt, grand_total = compute_boq_totals(
        raw_items, clamped_contingency
    )

    data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

    saved = save_boq_project(
        project_name=project_name.strip() or "Proposed Floor Plan BOQ",
        source_filename=file.filename,
        plot_area_sqft=max(1.0, plot_area_sqft),
        wall_height_ft=max(5.0, wall_height_ft),
        currency_symbol=currency_symbol.strip() or "₹",
        floorplan_data_uri=data_uri,
        extracted=extracted_dict,
        boq_items=norm_items,
        subtotal=subtotal,
        contingency_pct=clamped_contingency,
        contingency_amount=contingency_amt,
        grand_total=grand_total,
    )

    return {"status": "success", "project": saved}


@app.post("/api/recalculate")
def recalculate_boq(payload: RecalculateRequest):
    proj = get_boq_project(payload.project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    norm_items, subtotal, contingency_amt, grand_total = compute_boq_totals(
        payload.boq_items, payload.contingency_pct
    )

    updated = update_boq_project_items(
        project_id=payload.project_id,
        boq_items=norm_items,
        subtotal=subtotal,
        contingency_pct=payload.contingency_pct,
        contingency_amount=contingency_amt,
        grand_total=grand_total,
    )
    return {"status": "success", "project": updated}


@app.get("/api/projects/{project_id}/export-csv")
def export_boq_csv(project_id: int):
    proj = get_boq_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Item Code",
            "Trade",
            "Description",
            "Unit",
            "Quantity",
            f"Unit Rate ({proj['currency_symbol']})",
            f"Amount ({proj['currency_symbol']})",
            "Assumptions",
        ]
    )

    for item in proj["boq_items"]:
        writer.writerow(
            [
                item.get("item_code", ""),
                item.get("trade", ""),
                item.get("description", ""),
                item.get("unit", ""),
                item.get("quantity", 0),
                item.get("unit_rate", 0),
                item.get("amount", 0),
                item.get("assumptions", ""),
            ]
        )

    writer.writerow([])
    writer.writerow(["", "", "", "", "", "Subtotal", proj["subtotal"], ""])
    writer.writerow(
        [
            "",
            "",
            "",
            "",
            "",
            f"Contingency ({proj['contingency_pct']}%)",
            proj["contingency_amount"],
            "",
        ]
    )
    writer.writerow(["", "", "", "", "", "Grand Total", proj["grand_total"], ""])

    output.seek(0)
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in proj["project_name"])
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_BOQ.csv"'},
    )