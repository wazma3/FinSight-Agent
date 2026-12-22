"""Check the Docker HTTP/worker path from inside the API container, never the public network."""
import http.client
import json
import sys
import time
import uuid


def call(path,data=None,headers=None):
    conn=http.client.HTTPConnection('127.0.0.1',8000,timeout=4)
    try:
        body=None if data is None else json.dumps(data)
        conn.request('GET' if data is None else 'POST',path,body,{'Content-Type':'application/json',**(headers or {})})
        res=conn.getresponse()
        raw=res.read().decode()
        if res.status not in (200,202):
            raise RuntimeError(f'{path} HTTP {res.status}')
        return raw if path.endswith('/report') else json.loads(raw)
    finally:
        conn.close()


def check():
    if call('/healthz').get('status')!='ok':
        raise RuntimeError('API not ready')
    if '--health' in sys.argv:
        return
    meta=call('/v1/catalog')
    body=dict(companies=meta['companies'][:3],year=meta['years'][0],as_of='2100-12-31',focus='full')
    headers={'Idempotency-Key':uuid.uuid4().hex,'X-Revision':meta['revision']}
    key=call('/v1/runs',body,headers)['id']
    assert key==call('/v1/runs',body,headers)['id']
    route='/v1/runs/'+key
    for _ in range(600):
        record=call(route)
        if record['state'] in ('done','failed'):
            break
        time.sleep(0.5)
    assert record['state']=='done',record['state']
    result=record['result']
    assert result['runtime']=='langgraph' and result['revision']==meta['revision']
    assert len(result['items'])==len(body['companies']) and any(i['evidence'] for i in result['items'])
    assert result['summary'] in call(route+'/report')
    assert 'retrieval' in result['execution']
    for item in result['items']:
        for evidence in item['evidence']:
            if 'match' in evidence:
                m=evidence['match']
                assert evidence['text'][m['start']:m['end']]==m['excerpt']
    assert call(route)['result']==result
    if not meta['model']:
        body.update(focus='agent',question='哪些企业增收不增利，年报怎么解释？')
        agent_key=call('/v1/runs',body,{'X-Revision':meta['revision']})['id']
        for _ in range(600):
            record=call('/v1/runs/'+agent_key)
            if record['state'] in ('done','failed'):
                break
            time.sleep(0.5)
        assert record['state']=='done',record['state']
        audit=record['result']['execution']
        assert audit['strategy']=='local' and audit['model_calls']==0
        assert audit['steps'][0]['tool']=='compare_metrics'
        assert len(audit['steps'])<=meta['agent_max_rounds']
        print('PASS: offline multi-turn workflow through LangGraph')
        body.update(focus='team',question='比较经营表现和风险')
        team_key=call('/v1/runs',body,{'X-Revision':meta['revision']})['id']
        route='/v1/runs/'+team_key
        for _ in range(600):
            record=call(route)
            if record['state'] in ('done','failed'):
                break
            time.sleep(0.5)
        assert record['state']=='done',record['state']
        report=record['result'];team=report['collaboration']
        assert report['runtime']=='langgraph' and report['version']=='research-v4.0'
        assert team['parallel_phases']==[1] and team['review_rounds'] in (1,2)
        assert [row['role'] for row in team['timeline'][-2:]]==['critic','report']
        assert team['citations']==sum(len(i['evidence']) for i in report['items'])
        assert '分工与复核' in call(route+'/report') and call(route)['result']==report
        print('PASS: parallel team, independent review and export through LangGraph')
    # Follow-ups always resolve locally and never send previous questions to a provider.
    route='/v1/runs/'+key
    follow={'question':'全组毛利率呢？'}
    preview=call(route+'/preview',follow)
    assert preview['request']['companies']==body['companies'] and preview['revision']==meta['revision']
    token={'Idempotency-Key':uuid.uuid4().hex}
    child=call(route+'/follow',follow,token)['id']
    assert call(route+'/follow',follow,token)['id']==child
    for _ in range(600):
        record=call('/v1/runs/'+child)
        if record['state'] in ('done','failed'):
            break
        time.sleep(0.5)
    assert record['state']=='done',record['state']
    result=record['result']
    assert result['context']['parent']==key and result['execution']['model_calls']==0
    assert result['version']=='research-v5.0' and result['runtime']=='langgraph'
    assert [r['id'] for r in call('/v1/runs/'+child+'/thread')['path']]==[key,child]
    assert '追问第 2 轮' in call('/v1/runs/'+child+'/report')
    print('PASS: pinned follow-up and persisted conversation branch',child)
    print('PASS: database, API, worker, LangGraph, citations, replay and export',key)


if __name__=='__main__':
    check()
