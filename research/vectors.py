"""Opt-in, local-only BGE models; never download weights or send passages to a remote API."""
from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path


def enabled():
    return bool(os.environ.get('FIN_EMBED_PATH','').strip())


def rerank_enabled():
    return bool(os.environ.get('FIN_RERANK_PATH','').strip())


@lru_cache(maxsize=2)
def model(path,kind):
    if not Path(path).is_dir():
        raise ValueError('本地模型目录不可用')
    from sentence_transformers import SentenceTransformer, CrossEncoder
    options=dict(device='cpu',local_files_only=True,trust_remote_code=False)
    if kind=='embed':
        return SentenceTransformer(path,model_kwargs={'use_safetensors':True},**options)
    return CrossEncoder(path,automodel_args={'use_safetensors':True},max_length=512,**options)


def _matrix(rows,n):
    if len(rows)!=n or not rows or len(rows[0])<2 or len(rows[0])>4096:
        raise ValueError('向量数量或维度错误')
    out=[]
    for row in rows:
        v=[float(x) for x in row]
        scale=math.sqrt(sum(x*x for x in v))
        if not scale or not math.isfinite(scale) or len(v)!=len(rows[0]):
            raise ValueError('向量不可用')
        out.append([x/scale for x in v])
    return out


def _encode(m,texts):
    out=m.encode(texts,normalize_embeddings=True,batch_size=16,show_progress_bar=False)
    return _matrix(out.tolist(),len(texts))


def init_pg():
    import psycopg
    with psycopg.connect(connect_timeout=3,options='-c statement_timeout=15000') as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
        conn.execute("""CREATE TABLE IF NOT EXISTS rag_vectors(
            scope TEXT NOT NULL,idx INTEGER NOT NULL,embedding vector NOT NULL,
            PRIMARY KEY(scope,idx))""")


def pg_scores(scope,model_path,texts,query,m):
    """Immutable per-batch, per-report exact vector index. Only compute new document vectors on cache miss."""
    import psycopg
    version=os.getenv('FIN_MODEL_REVISION','local-v1')
    manifest=json.dumps([scope,model_path,version,texts],ensure_ascii=False,separators=(',',':'))
    namespace=hashlib.sha256(manifest.encode()).hexdigest()
    settings={'connect_timeout':3,'options':'-c statement_timeout=4000'}
    with psycopg.connect(**settings) as conn:
        size=conn.execute('SELECT count(*) FROM rag_vectors WHERE scope=%s',(namespace,)).fetchone()[0]
    if size!=len(texts):
        rows=_encode(m,texts)
        with psycopg.connect(**settings) as conn, conn.cursor() as cur:
            cur.executemany('INSERT INTO rag_vectors(scope,idx,embedding) VALUES(%s,%s,%s::vector) ON CONFLICT(scope,idx) DO NOTHING',
                            [(namespace,i,json.dumps(v)) for i,v in enumerate(rows)])
    with psycopg.connect(**settings) as conn:
        data=conn.execute('SELECT idx,1-(embedding <=> %s::vector) FROM rag_vectors WHERE scope=%s ORDER BY idx',
                          (json.dumps(query),namespace)).fetchall()
    if [i for i,_ in data]!=list(range(len(texts))) or not all(math.isfinite(s) for _,s in data):
        raise ValueError('pgvector 返回异常')
    return [v for _,v in data]


def similarity(scope,query,texts):
    path=os.environ.get('FIN_EMBED_PATH','').strip()
    notes=[]
    try:
        m=model(path,'embed')
        q=_encode(m,[query])[0]
        if os.getenv('FIN_VECTOR_STORE')=='pgvector':
            try:
                return pg_scores(scope,path,texts,q,m),'BGE / pgvector',notes
            except Exception as exc:
                logging.warning('pgvector unavailable: %s',type(exc).__name__)
                notes.append('pgvector 不可用，改用内存余弦计算')
        rows=_encode(m,texts)
        if len(rows[0])!=len(q):
            raise ValueError('查询与文档向量维度不一致')
        return [sum(a*b for a,b in zip(q,row)) for row in rows],'BGE / CPU',notes
    except Exception as exc:
        logging.warning('BGE unavailable: %s',type(exc).__name__)
        return None,'',notes+['向量模型不可用，使用本地稀疏检索']


def rerank(query,texts):
    try:
        m=model(os.environ['FIN_RERANK_PATH'].strip(),'rerank')
        values=m.predict([(query,t) for t in texts],batch_size=8,show_progress_bar=False)
        scores=[float(v) for v in values]
        if len(scores)!=len(texts) or not all(math.isfinite(x) for x in scores):
            raise ValueError('重排分数不可用')
        return scores,[]
    except Exception as exc:
        logging.warning('Reranking unavailable: %s',type(exc).__name__)
        return None,['重排模型不可用，保留规则排序']
