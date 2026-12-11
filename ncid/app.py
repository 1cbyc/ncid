import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from ncid.data import ROOT
from ncid.predict import Predictor


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a message, not only spaces.")
        return value


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/api/predict":
            await self.app(scope, receive, send)
            return
        messages, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > 8192:
                await send({"type": "http.response.start", "status": 413,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body",
                            "body": b'{"detail":"Message body is too large."}'})
                return
            messages.append(message)
            if not message.get("more_body", False):
                break
        async def replay():
            return messages.pop(0) if messages else await receive()
        await self.app(scope, replay, send)


def create_app(predictor=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = predictor if predictor is not None else Predictor.load()
        yield

    app = FastAPI(title="NCID intent pilot", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(BodyLimit)

    @app.middleware("http")
    async def headers(request, call_next):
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
        return FileResponse(ROOT / "web/index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": app.state.predictor.selection["selected"]}

    @app.get("/api/summary")
    def summary():
        report = json.loads((ROOT / "reports/evaluation.json").read_text())
        name = report["selection"]["selected"]
        return {"records": report["validation"]["records"],
                "human_reviewed": report["validation"]["human_reviewed"],
                "test_records": report["validation"]["splits"]["test"],
                "model": name, "macro_f1": report["models"][name]["test"]["macro_f1"],
                "limitations": report["limitations"]}

    @app.post("/api/predict")
    async def predict(message: Message):
        try:
            return await run_in_threadpool(app.state.predictor.predict, message.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app


app = create_app()
