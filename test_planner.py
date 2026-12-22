"""Exercise the full HTTP tool protocol on loopback; never use real API credentials."""
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from ingest import BOOK,parse_book
from research import planner
from research.engine import run,render
from research.worker import tick
from research.store import Store


def response(name,args=None,ident='call_1'):
    fn={'name':name,'arguments':json.dumps(args or {})}
    return {'choices':[{'finish_reason':'tool_calls','message':{'content':'不可用于报告的模型文本',
             'tool_calls':[{'id':ident,'type':'function','function':fn}]}}]}


@contextmanager
def provider(reply):
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path,payload))
            result=reply(payload,len(seen))
            raw=json.dumps(result).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        t=Thread(target=server.serve_forever,args=(0.03,),daemon=True);t.start()
        settings={'FIN_API_KEY':'unit-test-only','FIN_MODEL':'mock','FIN_BASE_URL':f'http://127.0.0.1:{server.server_port}/v1'}
        try:
            with patch.dict(os.environ,settings):
                yield seen
        finally:
            server.shutdown();t.join()


class ToolCases(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'FIN_MODEL':'','FIN_BASE_URL':'','FIN_API_KEY':''})
        env.start();self.addCleanup(env.stop)
        self.snapshot=parse_book(BOOK.read_bytes())
        self.req=dict(companies=['澄川制造','青屿设备','岚石科技'],year=2024,as_of='2025-05-01',
                      focus='agent',question='澄川制造等企业中，哪些增收不增利，年报怎么解释？')

    def research(self,**changes):
        return run(dict(self.req,**changes),self.snapshot,'testing')

    def test_multi_turn_http_and_snapshot(self):
        def reply(payload,step):
            if step==1:
                return response('compare_metrics')
            if step==2:
                return response('find_discussion',{'topic':'profit'},'call_2')
            status=json.loads(payload['messages'][-1]['content'])
            return response('follow_up',{'topic':'cost' if status['no_hits'] else 'operations'},'call_3')
        with TemporaryDirectory() as tmp,provider(reply) as seen:
            store=Store(Path(tmp)/'demo.sqlite');store.init();store.ingest(BOOK)
            key=store.submit(self.req,'idem-01');tick(store)
            r=store.get(key)['result'];a=r['execution']
            self.assertEqual(len(seen),3)
            self.assertEqual(a['strategy'],'function_calling')
            self.assertEqual(a['model_calls'],3)
            self.assertTrue(all(path=='/v1/chat/completions' for path,_ in seen))
            self.assertTrue(all(body['tool_choice']=='required' for path,body in seen))
            self.assertEqual([msg['role'] for msg in seen[2][1]['messages']],['system','user','assistant','tool','assistant','tool'])
            self.assertEqual(seen[2][1]['messages'][-1]['tool_call_id'],'call_2')
            self.assertEqual(json.loads(seen[1][1]['messages'][-1]['content'])['discussion_targets'],2)
            self.assertEqual(a['steps'][2]['companies'],['C1','C3'])
            self.assertEqual(a['steps'][2]['unresolved'],['C3'])
            self.assertEqual(a['steps'][2]['topic'],'cost')
            self.assertIn('C17',render(r));self.assertIn('核心原料采购',render(r))
            for private in ['澄川制造','青屿设备','岚石科技','82.5','核心原料采购','v1.xlsx','unit-test-only','不可用于报告的模型文本']:
                self.assertNotIn(private,str(seen))
            for private in ['unit-test-only','不可用于报告的模型文本','call_2','messages']:
                self.assertNotIn(private,str(r))
            self.assertEqual(store.get(key)['result'],r)
            self.assertEqual(len(seen),3)

    def test_first_hit_limits_follow_up(self):
        self.snapshot[0]['text'][0][2]='本期毛利率发生变化。'
        r=self.research();steps=r['execution']['steps']
        self.assertEqual(steps[2]['companies'],['C3'])
        self.snapshot[2]['text'][0][2]='归母净利润同比下降。'
        r=self.research();self.assertEqual(len(r['execution']['steps']),2)
        self.assertFalse('补查一次' in str(r['trace']))

    def test_no_match_no_unnecessary_search(self):
        r=self.research(year=2023)
        self.assertEqual(len(r['execution']['steps']),1)
        self.assertIn('没有同时出现',r['summary'])
        self.assertNotIn('C1-T',str(r))

    def test_four_round_budget_and_different_tool_order(self):
        sequence=[('search_risks',{}),('compare_metrics',{}),('find_discussion',{'topic':'profit'}),('follow_up',{'topic':'broad'})]
        def reply(body,step):
            return response(*sequence[step-1],ident=f't{step}')
        with provider(reply) as seen:
            r=self.research(question='比较经营表现和风险');a=r['execution']
            self.assertEqual(a['model_calls'],4)
            self.assertEqual(a['strategy'],'function_calling')
            self.assertEqual([e['tool'] for e in a['steps']],[k for k,_ in sequence])
            for i,(_,body) in enumerate(seen):
                enabled={f['function']['name'] for f in body['tools']}
                self.assertIn(sequence[i][0],enabled)
                self.assertFalse(enabled & {n for n,_ in sequence[:i]})
            self.assertEqual([e['id'] for e in r['items'][0]['evidence']].count('C1-F1'),1)

    def test_provider_cannot_change_scope_or_publish_text(self):
        duplicate=response('compare_metrics')
        duplicate['choices'][0]['message']['tool_calls']*=2
        for bad in (response('unknown'),response('compare_metrics',{'year':2099}),response('follow_up'),duplicate,{},
                    {'choices':[{'finish_reason':'stop','message':{'content':'虚构结论'}}]}):
            with self.subTest(bad=bad),provider(lambda *_:bad) as seen:
                r=self.research();a=r['execution']
                self.assertEqual(a['strategy'],'fallback')
                self.assertEqual(len(seen),1)
                self.assertIn('增收但归母净利润下降：澄川制造、岚石科技',r['summary'])
                self.assertEqual(r['items'][1]['metrics']['毛利率']['current'],'32.50%')
                self.assertTrue(all(t['source']=='local' for t in a['steps']))

    def test_same_topic_and_replayed_id_are_rejected(self):
        for last in [response('follow_up',{'topic':'profit'},'last'),response('follow_up',{'topic':'cost'},'call_1')]:
            replies=[response('compare_metrics'),response('find_discussion',{'topic':'profit'},'second'),last]
            with provider(lambda _,step:replies[step-1]):
                r=self.research();a=r['execution']
                self.assertEqual(a['strategy'],'fallback')
                self.assertEqual(a['steps'][-1]['topic'],'broad')
                self.assertEqual([e['source'] for e in a['steps']],['model','model','local'])
                self.assertIn('C17',render(r))

    def test_no_disclosure_no_external_request(self):
        with provider(lambda *_:{}) as seen:
            r=self.research(as_of='2024-12-01')
            self.assertFalse(seen);self.assertEqual(r['execution']['strategy'],'no_data')
            self.assertFalse(r['execution']['steps']);self.assertNotIn('核心原料',str(r))

    def test_model_roundtrip_through_graph_when_installed(self):
        try:
            import langgraph.graph
        except ImportError:
            self.skipTest('LangGraph not installed; run the Compose integration job')
        sequence=[response('compare_metrics'),response('find_discussion',{'topic':'cost'},'t2'),
                  response('follow_up',{'topic':'broad'},'t3')]
        with provider(lambda body,step:sequence[step-1]) as seen:
            r=run(self.req,self.snapshot,'demo',runtime='langgraph')
            self.assertEqual(len(seen),3)
            self.assertEqual(r['execution']['strategy'],'function_calling')
            self.assertEqual(r['execution']['steps'][2]['companies'],['C3'])
            self.assertIn('未找到可引用',r['summary'])

    def test_explicit_modes_never_call_model(self):
        with provider(lambda *_:{}) as seen:
            for mode in ('full','margin','risk'):
                self.research(focus=mode,question='')
            self.assertFalse(seen)

    def test_timeout_once_then_local_takeover(self):
        with patch('research.planner.configured',return_value=True),patch('research.planner.completion',side_effect=TimeoutError('private')) as service:
            r=self.research()
            self.assertEqual(service.call_count,1)
            self.assertIn('超时',r['execution']['fallback']);self.assertNotIn('private',str(r))
            self.assertIn('C17',render(r))

    def test_invalid_args_and_endpoint(self):
        bad=response('find_discussion',{'topic':'cost'})
        invalid=['{"topic":"profit","topic":"cost"}','null','[]','{"topic":false}','x'*512]
        for value in invalid:
            bad['choices'][0]['message']['tool_calls'][0]['function']['arguments']=value
            with self.assertRaises(ValueError):
                planner.decode(bad,{'find_discussion':['profit','cost']},set())
        for url in ('http://example.invalid/v1','https://user:pass@example.invalid','https://example.invalid/?foo=bar'):
            with self.assertRaises(ValueError):
                planner.endpoint(url)

    def test_question_and_history_compatibility(self):
        with self.assertRaises(ValueError):
            self.research(question='  ')
        old=deepcopy(self.research());del old['execution']
        self.assertIn('澄川制造',render(old))
        self.assertEqual(self.research(question='比较汇率风险')['execution']['steps'][0]['tool'],'search_risks')
        self.assertEqual(self.research(question='谁毛利率更高？')['mode'],'margin')
