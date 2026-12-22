"""Deterministic reruns: synthetic documents and fake dense encoders unless explicitly opted in."""
from contextlib import closing
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch,MagicMock

from ingest import BOOK,parse_book,load_db
from research.engine import run,render,add_quotes
from research.evaluate import evaluate,metrics
from research.retrieval import retrieve,children,rrf,ranks,risk_query
from research import vectors
from research.store import Store
from research.worker import tick
import agent


def params(question='比较外汇敞口风险',**changes):
    return dict(dict(companies=['澄川制造','青屿设备','岚石科技'],year=2024,
                     as_of='2025-05-01',focus='agent',question=question),**changes)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'FIN_MODEL':'','FIN_API_KEY':'','FIN_BASE_URL':'',
                                  'FIN_EMBED_PATH':'','FIN_RERANK_PATH':'','FIN_VECTOR_STORE':''})
        env.start();self.addCleanup(env.stop)
        self.rows=parse_book(BOOK.read_bytes())

    def compare(self,question,**kw):
        return run(params(question,**kw),self.rows,'abc')

    def test_scoped_rewrite(self):
        r=self.compare('比较外汇敞口风险')
        self.assertEqual([[e['cell'] for e in item['evidence']] for item in r['items']],[['C22'],['C21'],[]])
        self.assertNotIn('供应商',render(r));self.assertIn('汇率波动',render(r))
        self.assertIn('TF-IDF',r['execution']['retrieval'][0])
        self.assertIn('汇率',r['items'][0]['evidence'][0]['match']['terms'])
        self.assertIn('C22',agent.ask('外汇敞口风险',reports=self.rows)['locations']['R1'])

    def test_section_filter_and_cutoff(self):
        self.rows[0]['text'][0][2]='经营讨论中的汇率，不允许泄漏到风险结果。'
        self.rows[3]['text'][1][2]='上年汇率文本不得出现。'
        future=deepcopy(self.rows[0]);future.update(disclosed='2025-06-17',version='v2')
        future['text'][-1][2]='更正后的外汇风险，不得用于历史查询。';self.rows.append(future)
        r=self.compare('比较外汇风险');text=render(r)
        self.assertNotIn('不得',text);self.assertNotIn('不允许',text)
        self.assertIn('更正后',render(self.compare('比较外汇风险',as_of='2025-06-18')))
        r=self.compare('比较各家网络安全风险')
        self.assertTrue(all(not x['evidence'] for x in r['items']))

    def test_specific_unknown_and_overlapping_terms(self):
        for q in ['比较偿债风险','诉讼风险','利率风险','污染治理风险','客户集中风险']:
            self.assertFalse(self.compare(q)['items'][0]['evidence'],q)
        self.assertTrue(risk_query('列出所有风险',[])[1])
        self.assertFalse(agent.ask('利率风险',reports=self.rows)['evidence'])
        self.assertEqual(len(self.compare('比较毛利率和风险')['items'][0]['evidence']),6)
        self.assertFalse(risk_query('比较大客户风险',[])[1])

    def test_long_parent_exact_offsets_and_dedup(self):
        text='年报说明。'*110+'外币结算影响汇率敞口。'+'资料结束。'*67
        self.rows[0]['text'][-1][-1]=text
        self.rows[0]['text'].append([44,'风险因素',text]);self.rows[0]['refs'].append('C23')
        r=self.compare('汇率风险');e=r['items'][0]['evidence']
        self.assertEqual(len(e),1);m=e[0]['match']
        self.assertGreater(m['start'],0);self.assertIn('外币结算',m['excerpt'])
        self.assertEqual(m['excerpt'],text[m['start']:m['end']]);self.assertEqual(text,e[0]['text'])
        blocks=list(children(0,text));self.assertTrue(all(0<len(b.text)<=220 for b in blocks))
        self.assertEqual(blocks[-1].end,len(text))
        for a,b in zip(blocks,blocks[1:]):self.assertEqual(a.end-b.start,32)

    def test_tampered_citation_fails_closed(self):
        source=self.rows[0]
        with closing(load_db([source])) as db:
            hits,_=retrieve(db,0,source,'风险因素',['汇率'])
        for key,value in [('page',66),('cell','C99'),('text','不是来源原文'),('section','经营讨论')]:
            with self.assertRaises(ValueError):
                add_quotes({'tag':'C1','evidence':[]},source,[dict(hits[0],**{key:value})],'R','风险因素')
        hits[0]['match']['start']=1
        with self.assertRaises(ValueError):
            add_quotes({'tag':'C1','evidence':[]},source,hits,'R','风险因素')

    def test_fusion_and_rank_metrics(self):
        a=ranks([1,0.5,0]);b=ranks([0,1,0.6]);combined=rrf([a,b])
        self.assertEqual(max(combined,key=combined.get),1)
        self.assertAlmostEqual(combined[1],1/62+1/61)
        score=metrics([{'gold':['c'],'predicted':['b','c']},{'gold':[],'predicted':[]}])
        self.assertEqual(score['mrr@3'],0.5);self.assertEqual(score['ndcg@3'],round(1/math.log2(3),4))
        self.assertEqual(score['correct_abstentions'],1)

    def test_regression_questions(self):
        ev=evaluate();old,new=[ev[k]['scores'] for k in ('v2.1','v3-local')]
        self.assertGreaterEqual(new['recall@3'],old['recall@3'])
        self.assertGreater(new['correct_abstentions'],old['correct_abstentions'])
        self.assertEqual(new['unanswerable'],10)

    def test_bad_vectors_fallback_without_remote(self):
        for v in ([[0,0]],[[1,float('nan')]],[[1,2],[1,2,3]]):
            with self.assertRaises(ValueError):vectors._matrix(v,len(v))
        with patch.dict(os.environ,{'FIN_EMBED_PATH':'not-a-model','FIN_RERANK_PATH':'also-missing'}),self.assertLogs(level='WARNING'):
            r=self.compare('有哪些风险')
        self.assertEqual(len(r['execution']['notices']),2)
        self.assertEqual(len(r['items'][0]['evidence']),2)

    def test_mixed_channels_and_vector_store_failure(self):
        def batch(rows,**opts):
            result=MagicMock();result.tolist.return_value=[[1,0] for _ in rows];return result
        encoder=MagicMock();encoder.encode.side_effect=batch
        with patch.dict(os.environ,{'FIN_EMBED_PATH':'mock','FIN_VECTOR_STORE':'pgvector'}),patch.object(vectors,'model',return_value=encoder),patch.object(vectors,'pg_scores',side_effect=RuntimeError()),self.assertLogs(level='WARNING'):
            r=self.compare('外汇敞口风险')
        self.assertIn('dense',r['items'][0]['evidence'][0]['match']['ranks'])
        self.assertIn('pgvector',r['execution']['notices'][0]);self.assertFalse(r['items'][2]['evidence'])

    def test_model_rerank_is_confined_to_section(self):
        with patch.dict(os.environ,{'FIN_RERANK_PATH':'mock'}),patch.object(vectors,'rerank',return_value=([0.2,0.9],[])):
            r=self.compare('列出所有风险')
        self.assertEqual(r['items'][0]['evidence'][0]['cell'],'C21')
        self.assertEqual(r['execution']['steps'][0]['searches'][0]['rerank'],'BGE CrossEncoder')


@unittest.skipUnless(importlib.util.find_spec('pdfplumber'),'PDF dependency not installed')
class PdfTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'FIN_MODEL':'','FIN_API_KEY':'','FIN_BASE_URL':'','FIN_EMBED_PATH':'','FIN_RERANK_PATH':''})
        env.start();self.addCleanup(env.stop)
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.root=Path(folder.name);self.book=self.root/BOOK.name;shutil.copy(BOOK,self.book)
        self.store=Store(self.root/'test.sqlite3');self.store.init();self.old=self.store.ingest(self.book)
        s=BOOK.parent/'supplements';dest=self.root/'supplements';dest.mkdir()
        self.manifest=dest/'manifest.json';shutil.copy(s/'manifest.example.json',self.manifest)
        self.data=json.loads(self.manifest.read_text(encoding='utf-8'))
        shutil.copy(s/self.data[0]['file'],dest/self.data[0]['file'])

    def test_pdf_citation_reload_and_replay(self):
        current=self.store.ingest(self.book);self.assertNotEqual(current['revision'],self.old['revision'])
        key=self.store.submit(params('存货风险'));tick(self.store)
        r=self.store.get(key)['result'];ev=r['items'][0]['evidence'][0]
        self.assertEqual(ev['page'],2);self.assertIn('存货积压',ev['text']);self.assertIn('pdf',ev['source']['file'])
        self.assertNotIn('物流费用',render(r));self.assertIn('第 2 页',render(r))
        self.manifest.write_text('[]',encoding='utf-8');self.store.ingest(self.book)
        next_key=self.store.submit(params('存货风险'));tick(self.store)
        self.assertFalse(self.store.get(next_key)['result']['items'][0]['evidence'])
        self.assertEqual(self.store.get(key)['result'],r)

    def test_invalid_assignment_preserves_batch(self):
        for key,val in [('first',0),('last',80),('version','v3'),('file','../x.pdf'),('disclosed','2026-01-02'),('company','青屿设备')]:
            self.manifest.write_text(json.dumps([dict(self.data[0],**{key:val})]),encoding='utf-8')
            with self.assertRaises(ValueError):self.store.ingest(self.book)
            self.assertEqual(self.store.info(),self.old)

    def test_same_page_cannot_be_bound_twice(self):
        self.manifest.write_text(json.dumps([self.data[0],self.data[0]]),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'同一页'):self.store.ingest(self.book)
