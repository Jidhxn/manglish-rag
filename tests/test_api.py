import json
import os
import subprocess
import sys

from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_search_and_validation(assets, monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    from service.api import app
    with TestClient(app) as c:
        h = c.get('/health').json()
        assert h['status'] == 'ok' and h['passages'] == 40
        r = c.post('/search', json={'query': 'keralam thalasthanam?', 'k': 3})
        assert r.status_code == 200
        body = r.json()
        assert body['script'] == 'roman'
        assert body['normalized_query'] == 'കേരളം തലസ്ഥാനം?' and body['fix'] == 'lex'
        assert len(body['results']) == 3 and all('text' in x for x in body['results'])
        r = c.post('/search', json={'query': 'കേരളം', 'k': 2}).json()
        assert r['script'] == 'malayalam' and r['normalized_query'] == 'കേരളം'
        assert c.post('/search', json={'query': '', 'k': 3}).status_code == 422
        assert c.post('/search', json={'query': 'x' * 301}).status_code == 422
        assert c.post('/search', json={'query': 'mala', 'k': 50}).status_code == 422
        assert c.post('/answer', json={'query': 'mala'}).status_code == 503


def test_lexical_fix_finds_gold(assets):
    from service.config import Settings
    from service.search import Pipeline
    p = Pipeline(Settings(assets_dir=assets, use_bm25=True))
    ev = [l.split(',') for l in open(os.path.join(assets, 'eval_dev.csv'), encoding='utf-8').read().splitlines()[1:]]
    for qid, var, qt, text, gold in [(a, b, c, d, e) for a, b, c, d, *rest in ev for e in [','.join(rest)]]:
        top = [x['pid'] for x in p.search(text, 10)['results']]
        assert json.loads(gold.strip('"'))[0] in top, (text, top)


def test_eval_gate(assets, tmp_path):
    env = {**os.environ, 'MRAG_ASSETS_DIR': assets}
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'evals', 'run_eval.py')], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.load(open(os.path.join(ROOT, 'evals', 'results.json')))
    assert res['real']['recall10'] == 1.0 and res['native']['recall10'] == 1.0
    th = os.path.join(ROOT, 'evals', 'thresholds.json')
    saved = open(th).read()
    try:
        json.dump({'real': {'recall10': 1.01}}, open(th, 'w'))
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'evals', 'run_eval.py')], env=env, capture_output=True, text=True)
        assert r.returncode == 1 and 'FAIL real recall10' in r.stdout
    finally:
        open(th, 'w').write(saved)


def test_answer_with_stub_generator(assets, monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY', 'test-key')
    import service.api as api
    seen = {}
    def fake(model, question, passages):
        seen.update(model=model, q=question, n=len(passages))
        return 'ഉത്തരം [1]'
    monkeypatch.setattr(api, 'gemini_answer', fake)
    with TestClient(api.app) as c:
        r = c.post('/answer', json={'query': 'keralam', 'k': 5})
        assert r.status_code == 200, r.text
        b = r.json()
        assert b['answer'] == 'ഉത്തരം [1]' and len(b['results']) == 3 and 'generate' in b['timings_ms']
        assert seen == {'model': 'gemini-3.5-flash-lite', 'q': 'കേരളം', 'n': 3}
        monkeypatch.setattr(api, 'gemini_answer', lambda *a: (_ for _ in ()).throw(TimeoutError()))
        assert c.post('/answer', json={'query': 'keralam'}).status_code == 502


def test_gemini_fix_and_fallback(assets, monkeypatch):
    import service.search as S
    from service.config import Settings
    p = S.Pipeline(Settings(assets_dir=assets, transform='gemini'))
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    assert p.normalize('keralam puzha') == ('കേരളം പുഴ', 'lex')            # no key: the free fix
    monkeypatch.setenv('GEMINI_API_KEY', 'test-key')
    monkeypatch.setattr(S, 'gemini_rewrite', lambda model, q: 'കേരളത്തിലെ പുഴ')
    assert p.normalize('keralathile puzha') == ('കേരളത്തിലെ പുഴ', 'gemini')
    monkeypatch.setattr(S, 'gemini_rewrite', lambda model, q: 'Kerala river')  # no Malayalam letters: not trusted
    assert p.normalize('keralam puzha') == ('കേരളം പുഴ', 'lex')
    def boom(model, q):
        raise TimeoutError()
    monkeypatch.setattr(S, 'gemini_rewrite', boom)
    out = p.search('keralam puzha', 3)
    assert out['fix'] == 'lex' and len(out['results']) == 3
    assert p.normalize('കേരളം') == ('കേരളം', 'none')


def test_duk_table_wins_over_lexicon(assets):
    from service.config import Settings
    from service.search import Pipeline
    p = Pipeline(Settings(assets_dir=assets))
    assert p.word_fix('mala veedu') == 'മല വീട്'                             # lexicon only
    p.words['mala'] = 'മാല'                                                  # what a DUK entry does
    assert p.word_fix('Mala') == 'മാല'