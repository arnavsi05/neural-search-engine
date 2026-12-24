"""FastAPI serving for the shared retrieval pipeline."""
import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from dataio import papers
from engine import MODES, SCORE_MEANINGS, SearchEngine, positive_int
from index_store import IndexUnavailable
from models import (DENSE_MAX_LENGTH, DENSE_MODEL, DENSE_REVISION, RERANK_MAX_LENGTH,
                    RERANK_MODEL, RERANK_REVISION, configure_threads, synchronize)
from settings import rerank_settings


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]
    mode: Literal["overlap", "bm25", "dense", "hybrid", "rerank"]
    k: Annotated[int, Field(strict=True, ge=1, le=100)] = 10
    explain: Annotated[bool, Field(strict=True)] = False


def create_app(folder=Path("data/demo"), modes=MODES, device="cpu", threads=2, concurrency=1):
    modes = tuple(modes)
    positive_int(threads, "threads")
    positive_int(concurrency, "concurrency")
    if not modes or set(modes) - set(MODES):
        raise ValueError("Configure at least one valid search mode")
    neural = bool(set(modes) & {"dense", "hybrid", "rerank"})

    @asynccontextmanager
    async def lifespan(app):
        def initialize(catalog):
            if neural:
                configure_threads(threads)
            return SearchEngine({key: paper.text for key, paper in catalog.items()},
                                modes, device=device, folder=folder)

        app.state.slots = asyncio.Semaphore(concurrency)
        app.state.catalog, app.state.engine, app.state.error = {}, None, None
        app.state.settings = rerank_settings(folder)
        try:
            app.state.catalog = await run_in_threadpool(papers, folder)
            app.state.engine = await run_in_threadpool(initialize, app.state.catalog)
        except (IndexUnavailable, OSError) as error:
            app.state.error = str(error)
        yield

    app = FastAPI(title="Hybrid Search Engine", lifespan=lifespan)

    @app.get("/health")
    def health():
        ready = app.state.engine is not None
        record = {"ready": ready, "corpus_count": len(app.state.catalog),
                  "modes": modes if ready else (), "device": device,
                  "index": None, "models": {}}
        if ready and neural:
            record["index"] = app.state.engine.manifest or {"backend": "faiss.IndexFlatIP", "format": "memory"}
            record["models"]["dense"] = {"id": DENSE_MODEL, "revision": DENSE_REVISION,
                                          "max_length": DENSE_MAX_LENGTH}
        if ready and "rerank" in modes:
            record["models"]["rerank"] = {"id": RERANK_MODEL, "revision": RERANK_REVISION,
                                           "max_length": RERANK_MAX_LENGTH}
        if not ready:
            record["detail"] = app.state.error
        return JSONResponse(record, status_code=200 if ready else 503)

    @app.post("/search")
    async def search(request: SearchRequest):
        if app.state.engine is None:
            raise HTTPException(503, app.state.error)
        if request.mode not in modes:
            raise HTTPException(503, f"Mode {request.mode} is disabled")

        def retrieve():
            synchronize(device)
            start = time.perf_counter()
            ranking = app.state.engine.rank(request.query, request.mode, request.k,
                                            explain=request.explain, **app.state.settings)
            synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000
            hits = []
            for rank, (doc_id, score) in enumerate(ranking.hits, 1):
                paper = app.state.catalog[doc_id]
                snippet = " ".join(paper.abstract.split())
                hit = {"id": doc_id, "rank": rank, "title": paper.title,
                       "snippet": snippet[:240] + ("…" if len(snippet) > 240 else ""),
                       "score": score, "score_meaning": SCORE_MEANINGS[request.mode]}
                if request.explain:
                    hit["components"] = ranking.components[doc_id]
                hits.append(hit)
            return {"mode": request.mode, "elapsed_ms": elapsed, "hits": hits}

        async with app.state.slots:
            return await run_in_threadpool(retrieve)

    return app


app = create_app(
    folder=Path(os.getenv("SEARCH_DATA", "data/demo")),
    modes=os.getenv("SEARCH_MODES", ",".join(MODES)).split(","),
    device=os.getenv("SEARCH_DEVICE", "cpu"),
    threads=int(os.getenv("SEARCH_THREADS", "2")),
    concurrency=int(os.getenv("SEARCH_CONCURRENCY", "1")),
)
