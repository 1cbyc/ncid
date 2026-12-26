import argparse
import csv
import json
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from ncid.data import LABELS, ROOT
from ncid.review import STARTER_FIELDS

BLIND_FIELDS = [
    "review_id", "text", "reviewer_id", "review_date", "independent_labels",
    "naturalness", "language_variety", "notes",
]


class ReviewUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1, max_length=120)
    reviewer_id: str = Field(min_length=1, max_length=80)
    decision: str = Field(default="keep")
    labels: list[str] = Field(default_factory=list)
    language_variety: str = Field(default="")
    naturalness: str = Field(default="natural")
    corrected_text: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=1000)


class WorksheetStore:
    def __init__(self, target: Path):
        self.target = target.resolve()
        if self.target.is_dir():
            if (self.target / "review.csv").exists():
                self.mode = "starter"
                self.csv_path = self.target / "review.csv"
                self.fieldnames = STARTER_FIELDS
            elif (self.target / "blind-review.csv").exists():
                self.mode = "blind"
                self.csv_path = self.target / "blind-review.csv"
                self.fieldnames = BLIND_FIELDS
            else:
                raise FileNotFoundError(f"No review.csv or blind-review.csv in {self.target}")
            self.source = (
                json.loads((self.target / "source.json").read_text())
                if (self.target / "source.json").exists()
                else {}
            )
            self.jsonl_path = None
        elif self.target.is_file() and self.target.suffix == ".jsonl":
            self.mode = "draft_jsonl"
            self.jsonl_path = self.target
            self.csv_path = self.target.with_suffix(".reviews.json")
            self.fieldnames = []
            self.source = {"dataset": self.target.name, "blind": False}
        else:
            raise FileNotFoundError(f"Unsupported review target: {self.target}")

    def list_items(self) -> list[dict]:
        if self.mode == "starter":
            with self.csv_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            return [
                {
                    "item_id": row["id"],
                    "text": row["text"],
                    "current_labels": [x for x in row["current_labels"].split(",") if x],
                    "current_language_variety": row["current_language_variety"],
                    "decision": row["decision"],
                    "labels": [x for x in row["corrected_labels"].split(",") if x],
                    "language_variety": row["corrected_language_variety"],
                    "corrected_text": row["corrected_text"],
                    "naturalness": row["naturalness"],
                    "notes": row["reviewer_notes"],
                    "reviewer_id": row["reviewer_id"],
                    "review_date": row["review_date"],
                }
                for row in rows
            ]
        if self.mode == "blind":
            with self.csv_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            return [
                {
                    "item_id": row["review_id"],
                    "text": row["text"],
                    "current_labels": [],
                    "current_language_variety": "",
                    "decision": "annotated" if row["independent_labels"].strip() else "",
                    "labels": [x.strip() for x in row["independent_labels"].split(",") if x.strip()],
                    "language_variety": row["language_variety"],
                    "corrected_text": "",
                    "naturalness": row["naturalness"],
                    "notes": row["notes"],
                    "reviewer_id": row["reviewer_id"],
                    "review_date": row["review_date"],
                }
                for row in rows
            ]
        records = [json.loads(line) for line in self.jsonl_path.read_text().splitlines() if line.strip()]
        saved = json.loads(self.csv_path.read_text()) if self.csv_path.exists() else {}
        items = []
        for rec in records:
            rev = saved.get(rec["id"], {})
            items.append({
                "item_id": rec["id"],
                "text": rec["text"],
                "current_labels": rec["labels"],
                "current_language_variety": rec["language_variety"],
                "phenomena": rec.get("phenomena", []),
                "split": rec.get("split", ""),
                "decision": rev.get("decision", ""),
                "labels": rev.get("labels", []),
                "language_variety": rev.get("language_variety", ""),
                "corrected_text": rev.get("corrected_text", ""),
                "naturalness": rev.get("naturalness", ""),
                "notes": rev.get("notes", ""),
                "reviewer_id": rev.get("reviewer_id", ""),
                "review_date": rev.get("review_date", ""),
            })
        return items

    def save_item(self, update: ReviewUpdate) -> dict:
        labels = sorted(set(update.labels))
        if labels and not set(labels) <= set(LABELS):
            raise ValueError("One or more labels are not in the NCID taxonomy.")
        if len(labels) > 1 and {"needs_context", "out_of_scope"}.intersection(labels):
            raise ValueError("needs_context and out_of_scope are exclusive routing labels.")
        if update.naturalness not in {"natural", "needs_edit", "unsure"}:
            raise ValueError("Naturalness must be natural, needs_edit, or unsure.")
        if update.language_variety and update.language_variety not in {"en-NG", "pcm", "code_switched"}:
            raise ValueError("Language variety must be en-NG, pcm, or code_switched.")
        today = date.today().isoformat()

        if self.mode == "starter":
            if update.decision not in {"keep", "change", "unsure"}:
                raise ValueError("Decision must be keep, change, or unsure.")
            if update.decision == "unsure" and not update.notes.strip():
                raise ValueError("An unsure decision requires a note.")
            if update.language_variety == "code_switched":
                raise ValueError("Starter v0.1 worksheet supports en-NG or pcm.")
            with self.csv_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            found = False
            for row in rows:
                if row["id"] == update.item_id:
                    found = True
                    row["decision"] = update.decision
                    row["corrected_text"] = update.corrected_text.strip() if update.decision == "change" else ""
                    row["corrected_labels"] = ",".join(labels) if update.decision == "change" else ""
                    row["corrected_language_variety"] = (
                        update.language_variety if update.decision == "change" else ""
                    )
                    row["naturalness"] = update.naturalness
                    row["reviewer_notes"] = update.notes.strip()
                    row["reviewer_id"] = update.reviewer_id.strip()
                    row["review_date"] = today
                    break
            if not found:
                raise KeyError(f"Item not found: {update.item_id}")
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=STARTER_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            return {"status": "saved", "item_id": update.item_id, "review_date": today}

        if self.mode == "blind":
            if not labels:
                raise ValueError("Blind review requires at least one independent label.")
            with self.csv_path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            found = False
            for row in rows:
                if row["review_id"] == update.item_id:
                    found = True
                    row["reviewer_id"] = update.reviewer_id.strip()
                    row["review_date"] = today
                    row["independent_labels"] = ",".join(labels)
                    row["naturalness"] = update.naturalness
                    row["language_variety"] = update.language_variety
                    row["notes"] = update.notes.strip()
                    break
            if not found:
                raise KeyError(f"Item not found: {update.item_id}")
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=BLIND_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            return {"status": "saved", "item_id": update.item_id, "review_date": today}

        if update.decision not in {"keep", "change", "unsure", "reject"}:
            raise ValueError("Decision must be keep, change, unsure, or reject.")
        records = {
            json.loads(line)["id"]
            for line in self.jsonl_path.read_text().splitlines()
            if line.strip()
        }
        if update.item_id not in records:
            raise KeyError(f"Item not found: {update.item_id}")
        saved = json.loads(self.csv_path.read_text()) if self.csv_path.exists() else {}
        saved[update.item_id] = {
            "decision": update.decision,
            "labels": labels,
            "language_variety": update.language_variety,
            "corrected_text": update.corrected_text.strip(),
            "naturalness": update.naturalness,
            "notes": update.notes.strip(),
            "reviewer_id": update.reviewer_id.strip(),
            "review_date": today,
        }
        self.csv_path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
        return {"status": "saved", "item_id": update.item_id, "review_date": today}


def create_review_app(target: Path) -> FastAPI:
    store = WorksheetStore(target)
    app = FastAPI(title="NCID Review Workbench", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web/review.html")

    @app.get("/api/meta")
    def meta():
        items = store.list_items()
        completed = sum(1 for item in items if item["decision"])
        return {
            "mode": store.mode,
            "target": store.target.name,
            "labels": list(LABELS),
            "total": len(items),
            "completed": completed,
            "source": store.source,
        }

    @app.get("/api/items")
    def items():
        return {"items": store.list_items()}

    @app.post("/api/items")
    def save_item(update: ReviewUpdate):
        try:
            return store.save_item(update)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run local NCID review workbench.")
    parser.add_argument("--target", type=Path, required=True,
                        help="Worksheet directory (starter/blind) or v0.2 draft JSONL file.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    uvicorn.run(create_review_app(args.target), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
