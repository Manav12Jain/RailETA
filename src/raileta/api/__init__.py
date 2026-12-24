"""Loopback HTTP interface. Interactive docs at /docs."""

from datetime import date as Date, datetime
from typing import Annotated, Literal
from fastapi import Depends, FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
from raileta import read_metrics
from raileta.inference.service import Service, service

app = FastAPI(title="RailETA", description="Replay of September 2024 data, not live")
Engine = Annotated[Service, Depends(service)]


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid")
    train: int = Field(gt=0)
    date: Date
    station: str = Field(min_length=1, max_length=12)
    delay: int | None = Field(default=None, ge=0, le=10080)


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health")
def health():
    return {"status": "ok", "mode": "historical replay"}


@app.get("/trains")
def search(engine: Engine, q: str = ""):
    return engine.search(q)


@app.get("/trains/{train_no}/runs")
def runs(train_no: int, engine: Engine):
    return engine.runs(train_no)


@app.get("/trains/{train_no}/route")
def route(train_no: int, engine: Engine, date: Date | None = None):
    return engine.route(train_no, str(date) if date else None)


@app.post("/predict")
def predict(body: Forecast, engine: Engine):
    return engine.forecast(body.train, str(body.date), body.station, body.delay)


@app.get("/stations/{code}/board")
def board(code: str, at: datetime, engine: Engine):
    return engine.overview(at, code)


@app.get("/connection-risk")
def risk(
    train: int,
    date: Date,
    station: str,
    target: str,
    deadline: datetime,
    engine: Engine,
    delay: int | None = Query(default=None, ge=0, le=10080),
):
    if deadline.tzinfo:
        raise ValueError("Use railway local time without a UTC offset")
    return engine.risk(train, str(date), station, target, deadline, delay)


@app.get("/control-room")
def control(at: datetime, engine: Engine):
    return engine.overview(at)


@app.get("/analytics/hotspots")
def hotspots(engine: Engine, by: Literal["station", "zone", "hour"] = "station"):
    return engine.hotspots(by)


@app.get("/metrics")
def metrics():
    return read_metrics()


def run():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
