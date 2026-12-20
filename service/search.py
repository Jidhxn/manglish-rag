import json
import os
import re
import time
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from .config import Settings
from .tracing import observe

ML = re.compile('[' + chr(0x0d00) + '-' + chr(0x0d7f) + ']')
LAT = re.compile('[A-Za-z]')
TOKEN = re.compile(r'[A-Za-z]+|[^A-Za-z]+')


def is_roman(q: str) -> bool:
    return len(LAT.findall(q)) > len(ML.findall(q))


class BM25:
    """Okapi BM25 over character 4-grams, as a sparse matrix product."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.vec = CountVectorizer(analyzer='char_wb', ngram_range=(4, 4), lowercase=True, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()
        n = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        dfreq = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - dfreq + 0.5) / (dfreq + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * dl[rows] / dl.mean())
        tf.data = (idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm)).astype(np.float32)
        self.wt = tf.T.tocsr()

    def search(self, q, k=100):
        qv = self.vec.transform([q]).tocsr()
        if qv.nnz == 0:
            return []
        s = np.asarray(self.wt[qv.indices].T @ qv.data).ravel()
        pos = np.flatnonzero(s > 0)
        return [int(i) for i in pos[np.argsort(-s[pos], kind='stable')[:k]]]


def rrf(lists, k=60, top=100):
    sc = {}
    for rl in lists:
        for r, i in enumerate(rl):
            sc[i] = sc.get(i, 0.0) + 1.0 / (k + r + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: (-x[1], x[0]))][:top]


class Pipeline:
    def __init__(self, s: Settings):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.s = s
        a = s.assets_dir
        with open(os.path.join(a, 'corpus.json'), encoding='utf-8') as f:
            self.corpus = json.load(f)
        with open(os.path.join(a, 'meta.json'), encoding='utf-8') as f:
            self.meta = json.load(f)
        lex_f, duk_f = os.path.join(a, 'lexicon_top1.json'), os.path.join(a, 'duk_words.json')
        self.lexicon = json.load(open(lex_f, encoding='utf-8'))['rom2ml'] if os.path.exists(lex_f) else {}
        duk = json.load(open(duk_f, encoding='utf-8')) if os.path.exists(duk_f) else {}
        self.words = {**self.lexicon, **duk}     # DUK beat the lexicon on real Manglish, so its spelling wins
        self.encoder = SentenceTransformer(s.model or self.meta['model'], device=s.device)
        self.index = faiss.read_index(os.path.join(a, 'index.faiss'))
        assert self.index.ntotal == len(self.corpus), 'index and corpus sizes differ'
        self.bm25 = BM25(self.corpus) if s.use_bm25 else None
        self.reranker = None
        if s.reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(s.reranker, device=s.device)

    def word_fix(self, q: str) -> str:
        return ''.join(self.words.get(t.lower(), t) if t[0].isalpha() and t.isascii() else t
                       for t in TOKEN.findall(q))

    def normalize(self, q: str) -> tuple[str, str]:
        """The query to search with, and which fix made it: 'none', 'lex' or 'gemini'."""
        if self.s.transform == 'none' or not is_roman(q):
            return q, 'none'
        if self.s.transform == 'gemini' and os.environ.get('GEMINI_API_KEY'):
            try:
                out = gemini_rewrite(self.s.gemini_model, q)
                if ML.search(out):
                    return out, 'gemini'
            except Exception:
                pass                                       # no answer, quota, timeout: use the free fix
        return self.word_fix(q), 'lex'

    @observe(name='search', as_type='retriever')
    def search(self, query: str, k: int = 5) -> dict:
        t = {}
        t0 = time.perf_counter()
        nq, fix = self.normalize(query)
        t['normalize'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        qv = self.encoder.encode([self.meta.get('query_prefix', '') + nq], normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)
        scores, ids = self.index.search(qv, 100)
        dense = [int(i) for i in ids[0] if i >= 0]
        dense_score = {int(i): float(x) for i, x in zip(ids[0], scores[0]) if i >= 0}
        t['dense'] = time.perf_counter() - t0
        cand, score = dense, dense_score
        if self.bm25 is not None:
            t0 = time.perf_counter()
            cand = rrf([dense, self.bm25.search(nq)])
            score = {p: 1.0 / (60 + r + 1) for r, p in enumerate(cand)}
            t['bm25'] = time.perf_counter() - t0
        if self.reranker is not None:
            t0 = time.perf_counter()
            top = cand[: self.s.rerank_depth]
            rs = self.reranker.predict([(nq, self.corpus[p]) for p in top], show_progress_bar=False)
            order = np.argsort(-np.asarray(rs), kind='stable')
            cand = [top[j] for j in order]
            score = {top[j]: float(rs[j]) for j in order}
            t['rerank'] = time.perf_counter() - t0
        res = [{'pid': p, 'score': score[p], 'text': self.corpus[p]} for p in cand[:k]]
        return {'query': query, 'script': 'roman' if is_roman(query) else 'malayalam', 'normalized_query': nq,
                'fix': fix, 'results': res, 'timings_ms': {n: round(1000 * v, 2) for n, v in t.items()}}


FEWSHOT = [('indiayude aadyathe pradhanamanthri aaraayirunnu?', 'ഇന്ത്യയുടെ ആദ്യത്തെ പ്രധാനമന്ത്രി ആരായിരുന്നു?'),
           ('1947 - l enthaanu sambhavichathu?', '1947-ൽ എന്താണ് സംഭവിച്ചത്?'),
           ('mobile phone kandupidichathu aaranu?', 'മൊബൈൽ ഫോൺ കണ്ടുപിടിച്ചത് ആരാണ്?'),
           ('kochiyile metro rail eppo thudangi?', 'കൊച്ചിയിലെ മെട്രോ റെയിൽ എപ്പോൾ തുടങ്ങി?')]
REWRITE = '''Rewrite the question in standard Malayalam script with exactly the same meaning.
The question is Manglish: Malayalam typed in English letters, with free spelling and some English words mixed in.
Convert every word into Malayalam script, including names, places and English words.
A number followed by "l" or "il" means "in" that number: 1947 - l is 1947-ൽ.
Do not answer the question, and do not add or leave out anything.
Reply with the rewritten question only.

Examples:
''' + '\n'.join('Manglish: %s\nMalayalam: %s' % e for e in FEWSHOT) + '''

Manglish: {q}
Malayalam:'''


def _client():
    from google import genai
    from google.genai import types
    return genai.Client(api_key=os.environ['GEMINI_API_KEY'], http_options=types.HttpOptions(timeout=20000))


@lru_cache(maxsize=4096)
@observe(name='rewrite', as_type='generation')
def gemini_rewrite(model: str, q: str) -> str:
    """The same prompt as the notebook's Gemini rewrite (Step 1.6), one query at a time, cached in memory."""
    r = _client().models.generate_content(model=model, contents=REWRITE.replace('{q}', q))
    line = ((r.text or '').strip().splitlines() or [''])[0].strip()
    return re.sub(r'^Malayalam:\s*', '', line)


GEN = '''You answer questions in Malayalam using ONLY the passages below.
If the passages do not contain the answer, reply exactly: NO_ANSWER
Otherwise answer in Malayalam in one or two sentences and cite passage numbers like [1].

Passages:
{ctx}

Question: {q}
Answer:'''


@observe(name='answer', as_type='generation')
def gemini_answer(model: str, question: str, passages: list[str]) -> str:
    client = _client()
    ctx = '\n\n'.join('[%d] %s' % (i + 1, p) for i, p in enumerate(passages))
    r = client.models.generate_content(model=model, contents=GEN.format(ctx=ctx, q=question))
    return (r.text or '').strip()