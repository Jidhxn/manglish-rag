"""Embed the corpus with the chosen retriever and write a FAISS index next to it.

usage: python scripts/build_index.py --export DIR --model NAME_OR_PATH [--out assets] [--push USER/REPO]
DIR is the export folder from the notebook (corpus.json, lexicon_top1.json, duk_words.json, eval_dev.csv).
"""
import argparse
import json
import os
import shutil

import numpy as np


def build(export, model, out, query_prefix='', passage_prefix='', batch=32, device=None):
    import faiss
    from sentence_transformers import SentenceTransformer
    os.makedirs(out, exist_ok=True)
    for f in ('corpus.json', 'lexicon_top1.json', 'duk_words.json', 'eval_dev.csv'):
        if os.path.exists(os.path.join(export, f)) and os.path.abspath(export) != os.path.abspath(out):
            shutil.copy(os.path.join(export, f), os.path.join(out, f))
    corpus = json.load(open(os.path.join(out, 'corpus.json'), encoding='utf-8'))
    m = SentenceTransformer(model, device=device)
    v = m.encode([passage_prefix + p for p in corpus], batch_size=batch, normalize_embeddings=True,
                 convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    faiss.write_index(index, os.path.join(out, 'index.faiss'))
    json.dump({'model': model, 'dim': int(v.shape[1]), 'passages': len(corpus), 'query_prefix': query_prefix},
              open(os.path.join(out, 'meta.json'), 'w'))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', default='assets')
    ap.add_argument('--query-prefix', default='')
    ap.add_argument('--passage-prefix', default='')
    ap.add_argument('--device', default=None)
    ap.add_argument('--push', default='', help='Hugging Face dataset repo to upload the assets to')
    a = ap.parse_args()
    build(a.export, a.model, a.out, a.query_prefix, a.passage_prefix, device=a.device)
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type='dataset', exist_ok=True)
        api.upload_folder(folder_path=a.out, repo_id=a.push, repo_type='dataset')
    print('assets written to', a.out)