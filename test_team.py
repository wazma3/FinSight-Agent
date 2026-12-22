"""End-to-end tests for scoped parallel research and bounded independent verification."""
from copy import deepcopy
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Thread, get_ident
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from ingest import BOOK, parse_book
from research import engine, review, team
from research.local import Desk
from research.store import Store
from research.worker import tick
from test_planner import provider, response


class TeamTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'FIN_MODEL':'','FIN_BASE_URL':'','FIN_API_KEY':''})
        env.start(); self.addCleanup(env.stop)
        self.snapshot=parse_book(BOOK.read_bytes())
        self.req=dict(companies=['澄川制造','青屿设备','岚石科技'],year=2024,as_of='2025-05-01',
                      focus='team',question='哪些企业增收不增利，它们有什么风险？')

    def report(self,**changes):
        return engine.run(dict(self.req,**changes),self.snapshot,'testing')

    def test_scoped_parallelism_and_order(self):
        # A sequential implementation will break the barrier; no timing/speed assertions.
        original=team.specialist
        for q,phase,roles in [(self.req['question'],2,['research','risk']),
                              ('比较经营表现和风险',1,['finance','risk'])]:
            with self.subTest(q=q):
                gate=Barrier(2,timeout=5); workers={}
                def coordinated(state,role):
                    if state['phase']+1==phase:
                        workers[role]=get_ident(); gate.wait()
                    return original(state,role)
                original_data=deepcopy(self.snapshot)
                with patch.object(team,'specialist',coordinated):
                    r=self.report(question=q)
                c=r['collaboration']
                self.assertEqual(len(set(workers.values())),2)
                self.assertEqual(c['parallel_phases'],[phase])
                self.assertEqual([e['role'] for e in c['timeline'] if e['phase']==phase],roles)
                self.assertEqual(c['checks'],15)
                self.assertEqual(c['citations'],sum(len(i['evidence']) for i in r['items']))
                self.assertEqual(original_data,self.snapshot)
                self.assertEqual(r['items'],self.report(question=q)['items'])

    def test_conditional_and_group_scopes(self):
        r=self.report(); c=r['collaboration']
        self.assertEqual(c['risk_scope'],['C1','C3'])
        self.assertEqual(c['research_scope'],['C1','C3'])
        self.assertIn('C3-R1',r['summary']);self.assertIn('C1-R1',r['summary'])
        self.assertTrue(all('-F' in e['id'] for e in r['items'][1]['evidence']))
        for q in ['哪些企业增收不增利，请同时列出各家风险','哪些企业增收不增利，比较所有公司的汇率风险']:
            r=self.report(question=q); c=r['collaboration']
            self.assertEqual(c['risk_scope'],['C1','C2','C3'])
            self.assertEqual(c['research_scope'],['C1','C3'])
            self.assertIn('C2-R1',r['summary'])
            self.assertEqual(c['parallel_phases'],[1])
        self.assertNotIn('C3-R1',r['summary'])

    def test_specific_risk_must_not_expand_to_all(self):
        r=self.report(question='哪些企业增收不增利，它们有什么外汇风险？')
        self.assertIn('C1-R1',r['summary']);self.assertNotIn('C3-R',r['summary'])
        r=self.report(question='哪些企业增收不增利，它们有什么地震风险？')
        self.assertIn('不代表不存在风险',r['summary'])
        self.assertFalse(any('-R' in e['id'] for i in r['items'] for e in i['evidence']))

    def test_other_companies_only_when_screen_is_definitive(self):
        q='哪些企业增收不增利，其余企业有什么风险？'
        r=self.report(question=q)
        self.assertEqual(r['collaboration']['risk_scope'],['C2'])
        self.assertEqual(r['collaboration']['research_scope'],['C1','C3'])
        self.assertIn('C2-R1',r['summary']);self.assertNotIn('C3-R',r['summary'])
        self.assertEqual(self.report(question='哪些企业增收不增利，它们有什么其他风险？')['collaboration']['risk_scope'],['C1','C3'])
        r=self.report(question=q,as_of='2025-03-30')
        self.assertEqual(r['collaboration']['risk_scope'],['C2'])
        self.assertEqual(r['collaboration']['research_scope'],[])
        self.assertIn('C2-R1',r['summary'])
        r=self.report(question=q,companies=['澄川制造','岚石科技'])
        self.assertEqual(r['collaboration']['risk_scope'],[])
        self.assertIn('未检索其余企业风险',r['summary'])

    def test_risk_topic_after_colon(self):
        r=self.report(question='哪些企业增收不增利，它们的风险：地震')
        self.assertIn('不代表不存在风险',r['summary'])
        r=self.report(question='比较经营表现和风险：汇率')
        risks=[e for i in r['items'] for e in i['evidence'] if '-R' in e['id']]
        self.assertEqual(len(risks),2)
        self.assertTrue(all('汇率' in e['text'] for e in risks))

    def test_minimal_role_selection(self):
        for q,role in [('谁的毛利率更高？','finance'),('比较各家汇率风险','risk')]:
            r=self.report(question=q)
            self.assertEqual([e['role'] for e in r['collaboration']['timeline']],['supervisor',role,'critic','report'])
            if role=='finance':
                self.assertIn('32.50%',r['summary']); self.assertEqual(r['status'],'complete')
                self.assertEqual(r['collaboration']['checks'],12)
            else:
                self.assertEqual(r['collaboration']['checks'],0)
                self.assertFalse(any(i['metrics'] for i in r['items']))

    def test_empty_incomplete_and_no_matching_reports(self):
        with patch.object(team.planner,'decide',side_effect=AssertionError('unexpected model planning')):
            empty=self.report(as_of='2025-01-01')
            self.assertEqual(empty['execution']['steps'],[])
            self.assertEqual(empty['execution']['strategy'],'no_data')
            self.assertEqual(empty['status'],'partial')
            partial=self.report(as_of='2025-03-30')
            self.assertEqual(partial['execution']['steps'][0]['companies'],['C2'])
            self.assertEqual(partial['items'][0]['status'],'unavailable')
            self.assertNotIn('C1-F',engine.render(partial))
            old=self.report(year=2023)
            self.assertEqual([s['tool'] for s in old['execution']['steps']],['compare_metrics'])
            self.assertEqual(old['collaboration']['risk_scope'],[])
            self.assertEqual(old['collaboration']['retries'],0)

    def test_only_missing_firms_retried_once(self):
        r=self.report(question='哪些企业增收不增利，原料成本有什么变化和风险？')
        steps=r['execution']['steps']; c=r['collaboration']
        self.assertEqual([s['companies'] for s in steps if s['tool']=='follow_up'],[['C3']])
        self.assertEqual([e['retry_targets'] for e in c['timeline'] if e['role']=='critic'],[['C3'],[]])
        self.assertEqual((c['retries'],c['review_rounds']),(1,2))
        self.assertIn('待补查：岚石科技',engine.render(r))
        self.assertEqual(r['status'],'partial')
        self.assertIn('未找到可引用的经营解释',r['summary'])

    def test_conflict_quarantine_and_alternate_source(self):
        phrase='本期归母净利润同比增长。'
        self.snapshot[0]['text'].append([20,'经营讨论',phrase]);self.snapshot[0]['refs'].append('C20')
        r=self.report(); c=r['collaboration']
        self.assertEqual([x['cell'] for x in c['conflicts']],['C20'])
        self.assertIn('隔离记录：澄川制造 第 20 页 C20',engine.render(r))
        self.assertNotIn(phrase,json.dumps(r,ensure_ascii=False))
        self.assertIn('核心原料采购',engine.render(r))
        self.assertEqual(r['items'][0]['metrics']['归母净利润']['change'],'-20.00%')
        self.assertEqual(c['retries'],1)

    def test_conflict_without_alternative_never_published(self):
        self.snapshot[0]['text'][0][2]='本期归母净利润增长。'
        r=self.report(); first=r['items'][0]
        self.assertFalse(any('-T' in e['id'] for e in first['evidence']))
        self.assertEqual(len(r['collaboration']['conflicts']),1)
        self.assertEqual(first['status'],'partial')
        self.assertIn('澄川制造：未找到可引用的经营解释',r['summary'])

    def test_direction_rule_excludes_other_scopes(self):
        pairs=review.original_pairs(self.snapshot[0],'full')
        for phrase in ('预计归母净利润增长','单位营业成本下降','营收增长率下降','毛利率降幅收窄',
                       '子公司营收下降','归母净利润同比下滑','营业收入同比增长','营收增速下降'):
            self.assertIsNone(review.conflict(phrase,pairs),phrase)
        self.assertEqual(review.conflict('本期归母净利润同比增长，但预计来年下降。',pairs),'归母净利润')
        self.assertEqual(review.conflict('营业收入同比减少',pairs),'营业收入')
        self.assertEqual(review.conflict('毛利率提高',pairs),'毛利率')

    def test_numeric_and_reference_tampering_blocks_publication(self):
        original=engine.execute
        def corrupt(state):
            result=original(state)
            if state['decision']['tool']=='search_risks':
                quote=next(e for e in result['items'][0]['evidence'] if '-R' in e['id'])
                quote['match']['excerpt']='不同的内容'
            return result
        with patch.object(engine,'execute',corrupt),self.assertRaisesRegex(ValueError,'证据偏移'):
            self.report()
        with patch.object(engine.agent,'change',return_value='0%'),self.assertRaisesRegex(ValueError,'同比'):
            self.report()
        with patch.object(engine,'measures',return_value=False),self.assertRaisesRegex(ValueError,'指标缺失'):
            self.report()

    def test_branch_cannot_inject_cross_company_reference(self):
        original=engine.execute
        def cross_reference(state):
            result=original(state)
            if state['decision']['tool']=='search_risks':
                result['items'][0]['evidence'][-1]['id']='C2-R999'
            return result
        with patch.object(engine,'execute',cross_reference),self.assertRaisesRegex(ValueError,'越权添加引用'):
            self.report()

    def test_unavailable_branch_and_hard_failure(self):
        original=engine.execute
        for role,tool in [('risk','search_risks'),('research','find_discussion'),('finance','compare_metrics')]:
            def timeout(state):
                if state['decision']['tool']==tool:
                    raise TimeoutError('simulated')
                return original(state)
            with patch.object(engine,'execute',timeout):
                if role=='finance':
                    with self.assertRaises(TimeoutError):
                        self.report()
                    continue
                r=self.report()
                self.assertEqual(r['status'],'partial')
                self.assertEqual(r['collaboration']['failures'],[role])
                self.assertIn('检索服务不可用',engine.render(r))
                self.assertIn('C1-F3',r['summary'])
                if role=='research':
                    self.assertEqual(r['collaboration']['retries'],0)
                    self.assertIn('C3-R1',r['summary'])

    def test_only_research_exposes_topic_selection(self):
        def reply(payload,step):
            return (response('find_discussion',{'topic':'profit'},'t1') if step==1 else
                    response('follow_up',{'topic':'broad'},'t2'))
        with provider(reply) as seen:
            r=self.report(question='澄川制造等企业中哪些增收不增利，它们有什么风险？')
            self.report(question='谁的毛利率更高？');self.report(question='比较风险')
        self.assertEqual([[t['function']['name'] for t in p['tools']] for _,p in seen],
                         [['find_discussion'],['follow_up']])
        self.assertEqual(r['execution']['model_calls'],2)
        self.assertEqual(r['execution']['strategy'],'function_calling')
        sent=json.dumps(seen,ensure_ascii=False)
        for term in ('澄川制造','110.00','核心原料采购','海外客户以外币结算'):
            self.assertNotIn(term,sent)
        self.assertNotIn('不可用于报告的模型文本',engine.render(r))

    def test_disallowed_role_falls_back_locally(self):
        with provider(lambda p,n:response('compare_metrics')) as seen:
            r=self.report()
        self.assertEqual(len(seen),1)
        self.assertEqual(r['execution']['strategy'],'fallback')
        self.assertIn('C1-T1',r['summary'])
        self.assertTrue(all(s['source']=='local' for s in r['execution']['steps']))

    def test_legacy_and_invalid_requests(self):
        r=self.report(focus='agent')
        self.assertNotIn('collaboration',r); self.assertNotIn('分工与复核',engine.render(r))
        for q in ('','买入哪家公司','比较2023年营收'):
            with self.assertRaises(ValueError):
                self.report(question=q)

    def test_http_export_and_replay_after_batch_switch(self):
        class Handler(Desk):
            def log_message(self,*args):
                pass
        with TemporaryDirectory() as tmp,ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            store=Store(Path(tmp)/'demo.sqlite');store.init();meta=store.ingest(BOOK)
            updated=Path(tmp)/'replacement.xlsx'
            with ZipFile(BOOK) as src, ZipFile(updated,'w') as dst:
                for name in src.namelist():
                    dst.writestr(name,src.read(name))
                dst.comment=b'new batch'
            server.store,server.book=store,updated
            t=Thread(target=server.serve_forever,args=(0.03,),daemon=True);t.start()
            def call(path,body=None):
                conn=HTTPConnection('127.0.0.1',server.server_port,timeout=5)
                try:
                    conn.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),
                                 {'Content-Type':'application/json','X-Revision':meta['revision']})
                    res=conn.getresponse();data=res.read().decode();self.assertIn(res.status,(200,202),data)
                    return data if path.endswith('/report') else json.loads(data)
                finally:
                    conn.close()
            try:
                url='/v1/runs/'+call('/v1/runs',self.req)['id']
                self.assertNotEqual(call('/v1/reload',{})['revision'],meta['revision'])
                self.assertTrue(tick(store));report=call(url)['result']
                self.assertEqual(report['revision'],meta['revision'])
                self.assertIn('分工与复核',call(url+'/report'))
                self.assertEqual(call(url+'/report'),engine.render(report))
                self.assertEqual(call(url)['result'],report)
            finally:
                server.shutdown();t.join()

    @unittest.skipUnless(find_spec('langgraph'),'LangGraph available in service image')
    def test_langgraph_parity(self):
        for q in [self.req['question'],'谁的毛利率更高？','比较各家风险','比较经营表现和风险']:
            r=engine.run(dict(self.req,question=q),self.snapshot,'testing','langgraph')
            local=self.report(question=q)
            for k in ('summary','items','status','version'):
                self.assertEqual(r[k],local[k])
            for obj in (r,local):
                for row in obj['collaboration']['timeline']:
                    row.pop('ms')
            self.assertEqual(r['collaboration'],local['collaboration'])


if __name__=='__main__':
    unittest.main()
