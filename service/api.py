import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import Settings
from .schemas import AnswerResponse, SearchRequest, SearchResponse
from .search import Pipeline, gemini_answer

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE['settings'] = s = Settings.from_env()
    STATE['pipeline'] = Pipeline(s)
    yield
    STATE.clear()


app = FastAPI(title='Manglish-Proof RAG', version='1.0', lifespan=lifespan)


@app.get('/health')
def health():
    p = STATE.get('pipeline')
    return {'status': 'ok' if p else 'loading', 'passages': len(p.corpus) if p else 0,
            'model': p.meta.get('model') if p else None}


@app.post('/search', response_model=SearchResponse)
def search(req: SearchRequest):
    return STATE['pipeline'].search(req.query, req.k)


@app.post('/answer', response_model=AnswerResponse)
def answer(req: SearchRequest):
    if not os.environ.get('GEMINI_API_KEY'):
        raise HTTPException(status_code=503, detail='GEMINI_API_KEY is not set on the server')
    out = STATE['pipeline'].search(req.query, min(req.k, 3))
    t0 = time.perf_counter()
    try:
        text = gemini_answer(STATE['settings'].gemini_model, out['normalized_query'], [r['text'] for r in out['results']])
    except Exception as e:
        raise HTTPException(status_code=502, detail='generation failed: %s' % type(e).__name__)
    out['timings_ms']['generate'] = round(1000 * (time.perf_counter() - t0), 2)
    return {**out, 'answer': text}