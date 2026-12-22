"""Offline behavior and HTTP acceptance tests; uses disposable copies, no real model access."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

from ingest import BOOK, parse_book
from research.engine import run, validate, render, choose
from research.local import Desk
from research.store import Store, Conflict
from research.worker import tick


def params(**kwargs):
    return dict(dict(companies=['澄川制造','青屿设备','岚石科技'],year=2024,
                     as_of='2025-05-01',focus='full',question=''),**kwargs)


class ResearchCases(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'FIN_MODEL':'','FIN_API_KEY':'','FIN_BASE_URL':''})
        env.start()
        self.addCleanup(env.stop)
        self.rows=parse_book(BOOK.read_bytes())

    def compare(self,**kwargs):
        return run(params(**kwargs),self.rows,'test')

    def test_income_and_evidence(self):
        result=self.compare()
        self.assertIn('青屿设备（32.50%）',result['summary'])
        self.assertIn('7.50 个百分点',result['summary'])
        a,b,c=result['items']
        self.assertEqual(a['metrics']['毛利率']['change'],'-5.00 个百分点')
        self.assertEqual(b['metrics']['营业收入']['current'],'60.00 亿元')
        self.assertIn('未找到相关原文',c['gaps'][0])
        self.assertNotIn('原料采购',str(c))
        self.assertEqual(len([s for s in result['trace'] if '岚石科技：补查一次' in s]),1)
        self.assertIn('澄川制造_2024!C17',render(result))
        self.assertIn('青屿设备_2024!B9:C9',render(result))
        self.assertEqual(result['status'],'partial')

    def test_scope_and_known_time(self):
        r=self.compare(as_of='2025-04-01')
        self.assertIn('不对全组排名',r['summary'])
        for i in [0,2]:
            item=r['items'][i]
            self.assertEqual(item['status'],'unavailable')
            self.assertFalse(item['evidence'] or item['metrics'])
            self.assertNotIn('disclosed',item)
        self.assertNotIn('核心原料',render(r))
        self.assertNotIn('2025-04-18',render(r))

    def test_select_latest_visible_and_block_ties(self):
        corrected=deepcopy(self.rows[0]);corrected.update(version='v2',disclosed='2025-05-09')
        corrected['rows']['营业收入'][1]='125'
        self.rows.append(corrected)
        v1=self.compare()['items'][0]
        v2=self.compare(as_of='2025-06-01')['items'][0]
        self.assertEqual(v1['version'],'v1');self.assertEqual(v2['metrics']['营业收入']['current'],'125.00 亿元')
        corrected['disclosed']=self.rows[0]['disclosed']
        self.assertIn('冲突',self.compare()['items'][0]['gaps'][0])

    def test_zero_and_negative(self):
        self.rows[0]['rows']['营业收入'][1]='0'
        self.rows[0]['rows']['归母净利润'][0]='-4'
        r=self.compare()
        a=r['items'][0]['metrics']
        self.assertEqual(a['毛利率']['current'],'不可比')
        self.assertIn('差额',a['归母净利润']['change'])
        self.assertIn('不对全组排名',r['summary'])

    def test_tied_leaders(self):
        result=self.compare(companies=['澄川制造','岚石科技'])
        self.assertIn('相同',result['summary'])

    def test_route_uses_only_needed_tools(self):
        with patch('agent.search',side_effect=AssertionError('unexpected search')):
            r=self.compare(focus='auto',question='哪家毛利率更高？')
            self.assertEqual(r['mode'],'margin')
            self.assertNotIn('归母净利润',str(r['items']))
        with patch('agent.facts',side_effect=AssertionError('unexpected financial query')):
            r=self.compare(focus='auto',question='比较各家汇率风险')
            self.assertEqual(r['mode'],'risk')
            self.assertTrue(all(not i['metrics'] for i in r['items']))
            self.assertIn('汇率',r['items'][0]['evidence'][0]['text'])
            self.assertNotIn('原料',str(r['items'][0]))

    def test_model_plan_and_timeout(self):
        client=MagicMock();client.__enter__.return_value=client;message=SimpleNamespace(content='margin')
        client.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)])
        mock=SimpleNamespace(OpenAI=MagicMock(return_value=client))
        with patch.dict(sys.modules,{'openai':mock}),patch.dict(os.environ,{'FIN_BASE_URL':'https://example.invalid','FIN_MODEL':'mock','FIN_API_KEY':'fake'}):
            request=params(focus='auto',question='比较经营情况')
            self.assertEqual(choose(request)[0],'margin')
            self.assertNotIn('澄川制造',str(client.chat.completions.create.call_args))
            message.content='bad'
            self.assertEqual(choose(request)[0],'full')
            client.chat.completions.create.side_effect=TimeoutError()
            self.assertIn('回退',choose(request)[1])

    def test_invalid_requests(self):
        for kw in [dict(companies=['澄川制造']*2),dict(year=True),dict(as_of='2024-02-31'),
                   dict(focus='auto',question='建议买入哪家公司'),dict(focus='sql'),dict(debug=True)]:
            with self.assertRaises(ValueError):
                validate(params(**kw),params()['companies'])

    def test_modified_metric_is_rejected(self):
        with patch('agent.facts',return_value={'营业收入':(10,12)}):
            with self.assertRaisesRegex(ValueError,'原始单元格'):
                self.compare()

    def test_unverified_quote_not_published(self):
        with patch('agent.search',return_value=[(24,'不是财报内容')]):
            with self.assertRaises(ValueError):
                self.compare()


class QueueCases(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'runs.sqlite3'
        self.book=Path(tmp.name)/'demo.xlsx'
        self.book.write_bytes(BOOK.read_bytes())
        self.store=Store(self.path);self.store.init();self.meta=self.store.ingest(self.book)

    def test_separate_instances_and_claim(self):
        key=self.store.submit(params())
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs=list(pool.map(lambda _:Store(self.path).claim(),range(6)))
        self.assertEqual([x['id'] for x in jobs if x],[key])

    def test_idempotency(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids=list(pool.map(lambda _:self.store.submit(params(),'request-key'),range(4)))
        self.assertEqual(len(set(ids)),1)
        with self.assertRaises(Conflict):
            self.store.submit(params(year=2023),'request-key')
        with self.assertRaises(Conflict):
            self.store.submit(params(),expected='another-batch')

    def test_stale_worker_cannot_overwrite_and_retries_bounded(self):
        key=self.store.submit(params());old=self.store.claim(-5);self.store.claim(-5);self.store.claim(-5)
        self.assertFalse(self.store.finish(old,{'bad':True}))
        self.assertIsNone(self.store.claim())
        self.assertEqual(self.store.get(key)['state'],'failed')
        self.assertEqual(self.store.get(key)['attempts'],3)

    def test_batch_pin_and_replay_after_restart(self):
        key=self.store.submit(params());old=self.meta['revision']
        changed=parse_book(BOOK.read_bytes());changed[0]['rows']['营业收入'][1]='135'
        self.book.write_bytes(b'different fixture')
        with patch('research.store.parse_book',return_value=changed):
            current=self.store.ingest(self.book)
        self.assertNotEqual(current['revision'],old)
        self.assertTrue(tick(self.store))
        replay=Store(self.path).get(key)
        self.assertEqual(replay['revision'],old)
        self.assertEqual(replay['result']['items'][0]['metrics']['营业收入']['current'],'110.00 亿元')
        new=self.store.submit(params());tick(self.store)
        self.assertEqual(self.store.get(new)['result']['items'][0]['metrics']['营业收入']['current'],'135.00 亿元')
        self.assertEqual(self.store.get(key),replay)
        with self.assertRaises(ValueError):
            self.store.ingest(self.book)
        self.assertEqual(self.store.info(),current)

    def test_failed_calculation_does_not_publish(self):
        key=self.store.submit(params())
        with patch('research.worker.run',side_effect=ValueError('not for publication')),self.assertLogs(level='ERROR'):
            tick(self.store)
        self.assertEqual(self.store.get(key)['state'],'failed')
        self.assertNotIn('not for publication',str(self.store.get(key)))
        self.assertIsNone(self.store.get(key)['result'])

    def test_local_http(self):
        with ThreadingHTTPServer(('127.0.0.1',0),Desk) as server:
            server.store=self.store;server.book=self.book
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            def call(path,payload=None,code=200):
                with closing(HTTPConnection('127.0.0.1',server.server_port,timeout=4)) as conn:
                    conn.request('GET' if payload is None else 'POST',path,None if payload is None else json.dumps(payload),{'Content-Type':'application/json'})
                    res=conn.getresponse();data=res.read().decode();self.assertEqual(res.status,code,data)
                    return json.loads(data) if res.getheader('Content-Type').startswith('application/json') else data
            try:
                self.assertIn('生成对比报告',call('/'))
                self.assertEqual(call('/v1/catalog')['count'],6)
                key=call('/v1/runs',params(),202)['id'];path='/v1/runs/'+key
                call(path+'/report',code=409)
                tick(self.store)
                self.assertEqual(call(path)['state'],'done')
                self.assertIn('7.50 个百分点',call(path+'/report'))
                self.assertEqual(call('/v1/runs')[0]['id'],key)
                self.assertEqual(call('/v1/reload',{})['revision'],self.meta['revision'])
                call('/v1/runs',params(year=True),422)
                call('/v1/runs/missing',code=404)
            finally:
                server.shutdown();thread.join()
