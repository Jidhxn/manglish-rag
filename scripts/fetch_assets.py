"""Download the index, corpus, lexicon and eval set from the Hugging Face dataset repo in MRAG_ASSETS_REPO."""
import os
import sys

from huggingface_hub import snapshot_download

repo = os.environ.get('MRAG_ASSETS_REPO', '')
out = os.environ.get('MRAG_ASSETS_DIR', 'assets')
if os.path.exists(os.path.join(out, 'index.faiss')):
    print('assets already present in', out)
    sys.exit(0)
if not repo:
    sys.exit('set MRAG_ASSETS_REPO (for example yourname/manglish-rag-assets) or put the assets in ' + out)
snapshot_download(repo, repo_type='dataset', local_dir=out)
print('assets downloaded to', out)