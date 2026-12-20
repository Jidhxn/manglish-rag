"""Gradio demo for Hugging Face Spaces. Space secrets: MRAG_ASSETS_REPO (and HF_TOKEN if that repo is private),
optional GEMINI_API_KEY for answers."""
import os
import subprocess
import sys

import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
if not os.path.exists(os.path.join(os.environ.get('MRAG_ASSETS_DIR', 'assets'), 'index.faiss')):
    subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'fetch_assets.py')], check=True)

from service.config import Settings  # noqa: E402
from service.search import Pipeline, gemini_answer  # noqa: E402

S = Settings.from_env()
P = Pipeline(S)


def ask(query, with_answer):
    query = (query or '').strip()[:300]
    if not query:
        return '', ''
    out = P.search(query, 3)
    md = []
    if with_answer and os.environ.get('GEMINI_API_KEY'):
        try:
            md.append('**Answer:** ' + gemini_answer(S.gemini_model, out['normalized_query'],
                                                     [r['text'] for r in out['results']]))
        except Exception as e:
            md.append('*Answer unavailable (%s).*' % type(e).__name__)
    for i, r in enumerate(out['results'], 1):
        md.append('**[%d]** %s' % (i, r['text']))
    return out['normalized_query'], '\n\n'.join(md)


with gr.Blocks(title='Manglish-Proof RAG') as demo:
    gr.Markdown('# Manglish-Proof RAG\nAsk in Malayalam script or in Manglish. '
                'Questions may be sent to the Gemini API, so do not type private information.')
    q = gr.Textbox(label='Your question', placeholder='keralathinte thalasthanam ethanu?')
    a = gr.Checkbox(label='Write an answer with Gemini', value=False)
    btn = gr.Button('Search')
    norm = gr.Textbox(label='Understood as')
    res = gr.Markdown()
    btn.click(ask, [q, a], [norm, res])
    q.submit(ask, [q, a], [norm, res])

if __name__ == '__main__':
    demo.launch()