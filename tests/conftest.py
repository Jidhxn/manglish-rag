"""Builds a tiny random model and a small corpus, so the tests need no downloads."""
import json
import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ML = ['കേരളം', 'തലസ്ഥാനം', 'നഗരം', 'പുഴ', 'മല', 'കടൽ', 'വീട്', 'സ്കൂൾ', 'പാട്ട്', 'സിനിമ']
ROM = ['keralam', 'thalasthanam', 'nagaram', 'puzha', 'mala', 'kadal', 'veedu', 'school', 'paattu', 'cinema']


def tiny_model(path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
    import torch
    torch.manual_seed(0)
    text = [' '.join(random.choice(ML + ROM) for _ in range(20)) for _ in range(300)]
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=300, special_tokens=['<s>', '<pad>', '</s>', '<unk>', '<mask>']))
    tok.post_processor = processors.TemplateProcessing(single='<s> $A </s>', pair='<s> $A </s> </s> $B </s>',
                                                       special_tokens=[('<s>', 0), ('</s>', 2)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token='<s>', eos_token='</s>', unk_token='<unk>',
                                   pad_token='<pad>', mask_token='<mask>', cls_token='<s>', sep_token='</s>',
                                   model_max_length=128)
    cfg = XLMRobertaConfig(vocab_size=fast.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32, max_position_embeddings=132, pad_token_id=1)
    hf = path + '-hf'
    XLMRobertaModel(cfg).save_pretrained(hf)
    fast.save_pretrained(hf)
    tr = Transformer(hf, max_seq_length=128)
    SentenceTransformer(modules=[tr, Pooling(tr.get_embedding_dimension(), pooling_mode='cls'), Normalize()]).save(path)
    return path


SYL = [('ക', 'ka'), ('ത', 'tha'), ('പ', 'pa'), ('മ', 'ma'), ('ല', 'la'), ('വ', 'va'), ('ര', 'ra')]


def unique_words(n):
    out = []
    for a in SYL:
        for b in SYL:
            for c in SYL:
                out.append((a[0] + b[0] + c[0] + 'ം', a[1] + b[1] + c[1][:-1] + 'am'))
    random.Random(1).shuffle(out)
    return out[:n]


@pytest.fixture(scope='session')
def assets(tmp_path_factory):
    random.seed(0)
    d = tmp_path_factory.mktemp('mrag')
    exp = d / 'export'
    exp.mkdir()
    keys = unique_words(40)                         # one unique key word per passage
    corpus = [k + ' ' + ' '.join(random.sample(ML, 3)) for k, _ in keys]
    lex = dict(zip(ROM, ML))
    lex.update({r: m for m, r in keys})
    json.dump(corpus, open(exp / 'corpus.json', 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump({'rom2ml': lex}, open(exp / 'lexicon_top1.json', 'w', encoding='utf-8'), ensure_ascii=False)
    rows = ['qid,variant,qtype,text,gold_pids']
    for i in range(6):
        rows.append('q%d,native,native,%s,"[%d]"' % (i, keys[i][0], i))
        rows.append('q%d,real1,real,%s ethanu,"[%d]"' % (i, keys[i][1], i))
    open(exp / 'eval_dev.csv', 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
    model = tiny_model(str(d / 'tiny'))
    from scripts.build_index import build
    out = build(str(exp), model, str(d / 'assets'))
    os.environ['MRAG_ASSETS_DIR'] = out
    return out