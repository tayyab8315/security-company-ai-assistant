"""Result exports (spec §13): CSV / Excel / PDF of a result table the
caller already received through chat/query. Authenticated; the data is
echoed from the caller's own result, so no new data access occurs.
Row/column caps keep exports bounded."""
from __future__ import annotations

import csv
import io

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.auth.deps import CurrentUser, get_current_user
from app.core.errors import AppError

router = APIRouter(prefix="/api/export", tags=["export"])

MAX_ROWS = 5000
MAX_COLS = 50


class ExportRequest(BaseModel):
    format: str = Field(pattern="^(csv|xlsx|pdf)$")
    title: str = "result"
    columns: list[str]
    rows: list[dict]


def _validate(body: ExportRequest) -> None:
    if not body.columns or len(body.columns) > MAX_COLS:
        err = AppError("columns must contain 1-50 names")
        err.status_code = 400
        raise err
    if len(body.rows) > MAX_ROWS:
        err = AppError(f"rows exceed maximum {MAX_ROWS}")
        err.status_code = 400
        raise err


def _csv_bytes(body: ExportRequest) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=body.columns, extrasaction="ignore")
    writer.writeheader()
    for row in body.rows:
        writer.writerow({c: row.get(c) for c in body.columns})
    return buf.getvalue().encode("utf-8")


def _xlsx_bytes(body: ExportRequest) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = (body.title or "result")[:31]
    ws.append(body.columns)
    for row in body.rows:
        ws.append([row.get(c) for c in body.columns])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _pdf_bytes(body: ExportRequest) -> bytes:
    """Minimal single/multi-page text PDF (no external dependency)."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    lines = [body.title or "Result", "", " | ".join(body.columns)]
    for row in body.rows:
        lines.append(" | ".join(str(row.get(c, "")) for c in body.columns))
    pages = [lines[i:i + 45] for i in range(0, len(lines), 45)] or [[body.title]]
    objects: list[bytes] = []
    # 1 catalog, 2 pages, then per page: page obj + content obj, last font
    font_id = 3 + 2 * len(pages)
    page_ids = [3 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    for i, page_lines in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        stream = ["BT /F1 10 Tf 40 800 Td 14 TL"]
        for line in page_lines:
            stream.append(f"({esc(line[:150])}) Tj T*")
        stream.append("ET")
        data = "\n".join(stream).encode("utf-8", "replace")
        objects.append(b"<< /Length " + str(len(data)).encode() + b" >>\nstream\n" + data + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF".encode()
    )
    return out.getvalue()


@router.post("")
def export_result(
    body: ExportRequest, user: CurrentUser = Depends(get_current_user)
) -> Response:
    _validate(body)
    if body.format == "csv":
        data, media, ext = _csv_bytes(body), "text/csv", "csv"
    elif body.format == "xlsx":
        data = _xlsx_bytes(body)
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ext = "xlsx"
    else:
        data, media, ext = _pdf_bytes(body), "application/pdf", "pdf"
    filename = f"{(body.title or 'result').replace(' ', '_')}.{ext}"
    return Response(
        content=data,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
