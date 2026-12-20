"""Retrieval eval gate: Recall@10, nDCG@10 and MRR@10 per query type; exits 1 if a threshold is missed."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from service.config import Settings  # noqa: E402
from service.search import Pipeline  # noqa: E402


def metrics(ranked, gold):
    gold = set(gold)
    ranks = [i + 1 for i, p in enumerate(ranked[:10]) if p in gold]
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), 10)))
    return {'recall10': len(ranks) / len(gold), 'mrr10': 1 / ranks[0] if ranks else 0.0,
            'ndcg10': sum(1 / np.log2(r + 1) for r in ranks) / idcg}


def main():
    s = Settings.from_env()
    p = Pipeline(s)
    ev = pd.read_csv(os.path.join(s.assets_dir, 'eval_dev.csv'), dtype={'qid': str})
    rows = []
    for r in ev.to_dict('records'):
        out = p.search(r['text'], 10)
        rows.append({'qid': r['qid'], 'qtype': r['qtype'],
                     **metrics([x['pid'] for x in out['results']], json.loads(r['gold_pids']))})
    df = pd.DataFrame(rows)
    res = {qt: {m: round(float(g.groupby('qid')[m].mean().mean()), 4) for m in ('recall10', 'ndcg10', 'mrr10')}
           for qt, g in df.groupby('qtype')}
    res['config'] = {'model': p.meta.get('model'), 'transform': s.transform, 'use_bm25': s.use_bm25,
                     'reranker': s.reranker}
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, 'results.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))
    th = json.load(open(os.path.join(here, 'thresholds.json')))
    fails = [(qt, m, res.get(qt, {}).get(m, 0.0), v) for qt, d in th.items() for m, v in d.items()
             if res.get(qt, {}).get(m, 0.0) < v]
    for qt, m, got, want in fails:
        print('FAIL %s %s = %.4f < %.4f' % (qt, m, got, want))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()