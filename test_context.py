"""V5 memory, persistence, mixed-era reports, and HTTP behavior on disposable data only."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import quote
from zipfile import ZipFile

from ingest import BOOK
from research.engine import render
from research.local import Desk
from research.store import Store,Conflict
from research.worker import tick

A,B,C='澄川制造','青屿设备','岚石科技'


class ContextCases(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'FIN_MODEL':'','FIN_API_KEY':'','FIN_BASE_URL':''})
        env.start(); self.addCleanup(env.stop)
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'research.db'
        self.store=Store(self.path);self.store.init();self.meta=self.store.ingest(BOOK)
        self.req=dict(companies=[A,B,C],year=2024,as_of='2025-05-01',focus='team',question='哪些企业增收不增利？')
        self.root=self.start()

    def start(self,**changes):
        key=self.store.submit(dict(self.req,**changes));self.finish(key);return key

    def finish(self,key,runtime='python'):
        self.assertTrue(tick(self.store,runtime))
        row=self.store.get(key);self.assertEqual(row['state'],'done',row['error'])
        return row['result']

    def ask(self,q,parent=None):
        key=self.store.follow(parent or self.root,{'question':q})
        return key,self.finish(key)

    def preview(self,q,parent=None):
        return self.store.follow(parent or self.root,{'question':q},preview=True)['request']

    def test_preview_does_not_queue_and_chain_is_recoverable(self):
        self.assertEqual(self.preview('它们有什么汇率风险？')['companies'],[A,C])
        self.assertEqual(len(self.store.recent()),1)
        first,r=self.ask('它们有什么汇率风险？')
        self.assertEqual(r['version'],'research-v5.0');self.assertEqual(r['mode'],'risk')
        self.assertEqual([i['company'] for i in r['items'] if i['evidence']],[A])
        self.assertIn('汇率',r['items'][0]['evidence'][0]['text'])
        self.store=Store(self.path);self.store.init()
        other,r=self.ask('其余企业呢？',first)
        self.assertEqual(r['request']['companies'],[B]);self.assertEqual(r['mode'],'risk')
        self.assertTrue(r['context']['inherited_topic'])
        single,r=self.ask('它的毛利率呢？',other)
        self.assertIn('32.50%',r['summary']);self.assertNotIn('最高',r['summary'])
        self.assertEqual([a['id'] for a in self.store.thread(single)['path']],[self.root,first,other,single])
        self.assertIn('追问第 4 轮：它的毛利率呢？',render(r));self.assertIn(other,render(r))
        self.assertEqual(self.preview('全组毛利率呢？',single)['companies'],[A,B,C])
        self.assertEqual(self.preview('入选的企业有什么风险？',single)['companies'],[A,C])

    def test_branch_and_sibling_isolation(self):
        left,_=self.ask('青屿设备的毛利率呢？');right,_=self.ask('岚石科技有什么风险？')
        self.assertEqual(self.preview('它的营收呢？',left)['companies'],[B])
        self.assertEqual(self.preview('它的营收呢？',right)['companies'],[C])
        self.assertEqual(len(self.store.thread(self.root)['children']),2)
        self.assertNotIn(left,str(self.store.thread(right)))
        root2=self.start(question='比较毛利率')
        with self.assertRaises(ValueError):
            self.preview('其余企业有什么风险？',root2)

    def test_specific_metric_ranking_and_ties(self):
        key=self.start(question='比较经营表现和风险')
        for metric,name in [('营收',A),('毛利率',B),('归母净利润',A),('营业成本',A)]:
            self.assertEqual(self.preview(metric+'最高的那家有什么风险？',key)['companies'],[name])
        with self.assertRaises(ValueError):self.preview('最高的那家有什么风险？',key)
        key=self.start(companies=[A,C],question='比较毛利率')
        with self.assertRaisesRegex(ValueError,'并列'):self.preview('最高的那家有什么风险？',key)
        key=self.start(question='比较风险')
        with self.assertRaises(ValueError):self.preview('毛利率最高的那家呢？',key)

    def test_explicit_and_unresolved_references(self):
        self.assertEqual(self.preview('澄川制造和岚石科技的毛利率呢？')['companies'],[A,C])
        self.assertEqual(self.preview('未命中的企业有什么风险？')['companies'],[B])
        for text in ['它的毛利率呢？','这三家风险呢？','前者的毛利率','第2家有什么风险',
                     '青屿设备以及其余企业毛利率','飞扬软件的毛利率呢？','青屿设备和飞扬软件的毛利率呢？',
                     '值得买入吗？','它们的股价风险','它们的季度营收','截至2025年4月的风险','明年利润呢？',
                     '2022年呢？','2023年和2024年的毛利率','',None,4,'a'*241,'风险\n风险']:
            with self.subTest(text=text),self.assertRaises(ValueError):self.preview(text)
        narrow=self.start(companies=[A,B])
        with self.assertRaises(ValueError):self.preview('岚石科技的营收',narrow)
        with self.assertRaises(ValueError):self.store.submit(dict(self.req,companies=[A]))
        with self.assertRaises(ValueError):self.store.follow(self.root,dict(question='风险',companies=[A]))

    def test_year_switch_vs_yoy_and_unchanged_cutoff(self):
        _,r=self.ask('上一年呢？')
        self.assertEqual(r['request']['year'],2023);self.assertEqual(r['request']['companies'],[A,B,C])
        self.assertIn('没有同时出现',r['summary'])
        _,r=self.ask('它们上一年毛利率呢？')
        self.assertEqual(r['request']['companies'],[A,C]);self.assertEqual(r['request']['year'],2023)
        self.assertEqual(r['request']['as_of'],self.req['as_of'])
        self.assertEqual(r['items'][0]['metrics']['毛利率']['current'],'30.00%')
        for text in ('营收较上年增长多少？','营业收入比上一年增长多少？','营收与上年相比增长多少？'):
            _,r=self.ask(text)
            self.assertEqual(r['request']['year'],2024)
            self.assertIn('110.00 亿元',r['summary']);self.assertIn('10.00%',r['summary'])
        with self.assertRaises(ValueError):self.preview('营收比2023年增长多少')

    def test_followup_summary_uses_current_evidence(self):
        self.assertEqual(self.preview('比较2023年全组毛利率')['year'],2023)
        self.assertEqual(self.preview('比较上一年毛利率')['year'],2023)
        _,r=self.ask('全组营业成本呢？')
        self.assertIn('82.50 亿元',r['summary']);self.assertIn('C1-F2',r['summary'])
        _,r=self.ask('它们的净利润下降原因是什么？')
        self.assertIn('核心原料采购',r['summary']);self.assertIn('C1-T1',r['summary'])
        self.assertIn('岚石科技：没有可核验的经营解释',r['summary'])
        first,r=self.ask('它们有什么汇率风险？')
        self.assertIn('海外客户以外币结算',r['summary']);self.assertIn('C1-R1',r['summary'])
        _,r=self.ask('其余企业呢？',first)
        self.assertIn('出口业务结算币种集中',r['summary']);self.assertNotIn('海外客户',r['summary'])

    def test_no_hits_no_widening_or_future_information(self):
        before=self.start(as_of='2025-03-30')
        with self.assertRaisesRegex(ValueError,'没有可确认'):self.preview('它们有什么风险？',before)
        self.assertEqual(self.preview('其余企业有什么风险？',before)['companies'],[B])
        _,r=self.ask('澄川制造的毛利率呢？',before)
        self.assertEqual(r['items'][0]['status'],'unavailable')
        self.assertFalse(r['items'][0]['evidence']);self.assertNotIn('2025-04-18',render(r))
        self.assertEqual(self.preview('上一年呢？',before)['companies'],[A,B,C])

    def test_no_data_and_generic_reason_followups(self):
        _,r=self.ask('为什么？')
        self.assertIn('核心原料采购',r['summary']);self.assertIn('没有可核验的经营解释',r['summary'])
        before=self.start(as_of='2025-01-01')
        _,r=self.ask('全组有什么风险？',before)
        self.assertIn('截止日没有可供比较',r['summary']);self.assertEqual(r['execution']['max_model_calls'],0)
        self.assertEqual(r['execution']['steps'],[])

    def test_new_workbook_never_replaces_pinned_source(self):
        prior=self.store.get(self.root)
        book=self.path.with_name('new.xlsx')
        with ZipFile(BOOK) as src, ZipFile(book,'w') as dst:
            for name in src.namelist():
                dst.writestr(name,src.read(name))
            dst.comment=b'new import'
        new=self.store.ingest(book);self.assertNotEqual(new['revision'],self.meta['revision'])
        _,r=self.ask('全组毛利率呢？')
        self.assertEqual(r['revision'],self.meta['revision'])
        self.assertEqual(self.store.get(self.root),prior)
        newer=self.start();self.assertEqual(self.store.get(newer)['revision'],new['revision'])
        self.assertEqual({e['revision'] for e in self.store.profile(A)['entries']},{self.meta['revision'],new['revision']})

    def test_retries_and_concurrent_idempotency(self):
        def submit(_):
            return Store(self.path).follow(self.root,{'question':'它们有什么风险？'},'token')
        with ThreadPoolExecutor(max_workers=5) as pool:
            keys=list(pool.map(submit,range(8)))
        self.assertEqual(len(set(keys)),1);self.assertEqual(len(self.store.recent()),2)
        with self.assertRaises(Conflict):self.store.follow(self.root,{'question':'全组毛利率呢？'},'token')
        with self.assertRaises(Conflict):self.preview('毛利率',keys[0])
        self.finish(keys[0]);self.assertFalse(tick(self.store))
        with self.assertRaises(Conflict):self.store.follow(keys[0],{'question':'它们有什么风险？'},'token')
        self.assertEqual(len(self.store.recent()),2)

    def test_failed_or_nonexistent_parent_and_depth_cap(self):
        key=self.store.submit(self.req);job=self.store.claim();self.store.finish(job,error='failure')
        with self.assertRaises(Conflict):self.preview('毛利率',key)
        with self.assertRaises(LookupError):self.preview('风险','x'*32)
        with patch('research.context.MAX_DEPTH',2):
            key,_=self.ask('全组毛利率呢？')
            with self.assertRaises(ValueError):self.preview('风险',key)
        self.assertEqual(len(self.store.recent()),3)

    def test_notes_are_versioned_private_and_not_report_evidence(self):
        note='关注备注不可用作事实：示例数字777。'
        body=dict(company=A,note=note,stamp='');saved=self.store.save_note(body)
        self.assertEqual(Store(self.path).profile(A)['note'],note)
        self.assertEqual(self.store.tracked(),[A]);self.assertFalse(self.store.profile(B)['note'])
        with self.assertRaises(Conflict):self.store.save_note(body)
        second=self.store.save_note(dict(saved,note=note+'修订'))
        with self.assertRaises(Conflict):self.store.save_note(dict(saved,note=''))
        with patch.dict(os.environ,{'FIN_MODEL':'mock','FIN_BASE_URL':'http://127.0.0.1:1','FIN_API_KEY':'mock'}),\
             patch('research.planner.completion',side_effect=AssertionError('follow-up must not call a model')) as call:
            key,r=self.ask('它们的经营表现呢？')
            call.assert_not_called();self.assertEqual(r['execution']['model_calls'],0)
        self.assertNotIn(note,render(r));self.assertNotIn(note,str(self.store.get(key)))
        self.assertNotIn(note,str(self.store.thread(key)))
        self.store.save_note(dict(second,note=''));self.assertFalse(self.store.tracked())
        self.assertEqual(len(self.store.profile(A)['entries']),2)
        self.assertEqual(len(self.store.profile(B)['entries']),1)
        with self.assertRaises(ValueError):self.store.save_note(dict(body,note='x'*501))
        with self.assertRaises(LookupError):self.store.save_note(dict(body,company='未导入企业'))

    def test_pre_v5_index_backfill_and_legacy_rerun(self):
        legacy=self.start(focus='margin',question='');before=self.store.get(legacy)
        with self.store.tx(True) as sql:
            sql('DROP TABLE company_runs');sql('DROP TABLE research_turns');sql('DROP TABLE research_notes')
        self.store.init();self.store.init();self.assertEqual(len(self.store.profile(A)['entries']),2)
        self.assertEqual(before,self.store.get(legacy))
        _,r=self.ask('上一年呢？',legacy)
        self.assertEqual((r['mode'],r['request']['year']),('margin',2023))
        self.assertEqual(self.store.thread(legacy)['path'][0]['turn'],1)

    def test_http_thread_preview_profiles_notes_and_export(self):
        class Handler(Desk):
            def log_message(self,*args):pass
        with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            server.store=self.store;server.book=BOOK
            t=Thread(target=server.serve_forever,args=(0.02,),daemon=True);t.start()
            def call(path,body=None,status=200):
                c=HTTPConnection('127.0.0.1',server.server_port,timeout=5)
                try:
                    c.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),
                              {'Content-Type':'application/json'})
                    res=c.getresponse();data=res.read().decode();self.assertEqual(res.status,status,data)
                    return data if path.endswith('/report') or path=='/' else json.loads(data)
                finally:c.close()
            try:
                self.assertIn('核对范围',call('/'));base='/v1/runs/'+self.root
                body={'question':'它们有什么汇率风险？'}
                self.assertEqual(call(base+'/preview',body)['request']['companies'],[A,C])
                call(base+'/preview',dict(body,year=2023),422)
                key=call(base+'/follow',body,202)['id'];url='/v1/runs/'+key
                call(url+'/follow',body,409);self.finish(key)
                self.assertIn('追问第 2 轮',call(url+'/report'))
                self.assertEqual(call(url+'/thread')['path'][0]['id'],self.root)
                self.assertEqual(call(base+'/thread')['children'][0]['id'],key)
                saved=call('/v1/notes',dict(company=A,note='跟踪汇率',stamp=''))
                self.assertEqual(call('/v1/profiles'),[A]);p=call('/v1/profile?company='+quote(A))
                self.assertEqual(p['entries'][0]['id'],key);self.assertEqual(p['note'],'跟踪汇率')
                call('/v1/notes',dict(saved,note=''));self.assertEqual(call('/v1/profiles'),[])
            finally:server.shutdown();t.join()

    @unittest.skipUnless(find_spec('langgraph'),'LangGraph required for Docker parity check')
    def test_graph_followup(self):
        key=self.store.follow(self.root,{'question':'其余企业有什么汇率风险？'})
        r=self.finish(key,'langgraph')
        self.assertEqual(r['request']['companies'],[B]);self.assertEqual(r['version'],'research-v5.0')
        self.assertEqual(r['runtime'],'langgraph');self.assertEqual(r['execution']['model_calls'],0)


if __name__=='__main__':
    unittest.main()
