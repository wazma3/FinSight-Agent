"""Lease-based research worker. Run with python -m research.worker."""
import logging
import os
import time
from research import vectors
from research.context import summarize
from research.engine import run, graph
from research.store import Store


def tick(store,runtime='python'):
    # CPU-only local neural inference may include a cold model load.
    job=store.claim(seconds=600 if vectors.enabled() or vectors.rerank_enabled() else 120)
    if not job:
        return False
    try:
        context=job.get('context')
        result=run(job['request'],job['snapshot'],job['revision'],runtime,followup=context is not None)
        if context:
            summarize(result)
            result['execution']['max_model_calls']=0
            result['context']=context
            result['version']='research-v5.0'
            result['trace'].insert(0,f"追问第 {context['turn']} 轮：{context['reason']}，沿用原批次与截止日")
    except Exception as exc:
        logging.error('job=%s failed type=%s',job['id'],type(exc).__name__)
        store.finish(job,error='任务未通过计算或证据校验，请核对模板和服务日志')
    else:
        if store.finish(job,result):
            logging.info('job=%s result=%s',job['id'],result['status'])
    return True


def serve(store,runtime='python'):
    while True:
        try:
            if not tick(store,runtime):
                time.sleep(0.65)
        except Exception as exc:
            logging.error('worker unavailable: %s',type(exc).__name__)
            time.sleep(3)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    graph()
    db=Store()
    db.init()
    if os.getenv('FIN_VECTOR_STORE')=='pgvector':
        try:
            vectors.init_pg()
        except Exception as exc:
            logging.warning('pgvector init failed: %s',type(exc).__name__)
    serve(db,'langgraph')
