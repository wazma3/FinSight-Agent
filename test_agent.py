"""离线回归用例：python -m unittest -v。测试时禁用所有真实外部模型调用。"""
import copy
import json
import os
import re
import sys
import threading
import unittest
from decimal import Decimal as D
from http.client import HTTPConnection
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from agent import SAMPLES, change
from pathlib import Path
from ingest import Catalog, BOOK
from agent import ask as query
from app import Handler, ThreadingHTTPServer

REPORTS = json.loads(Path(__file__).with_name('reports.json').read_text(encoding='utf-8'))

def ask(*args, **kwargs):
    kwargs.setdefault('reports', REPORTS)
    return query(*args, **kwargs)


@patch.dict(os.environ, {'FIN_MODEL':'', 'FIN_API_KEY':''})
class ResearchTests(unittest.TestCase):
    def test_income_bridge(self):
        result = ask(SAMPLES[0])
        self.assertEqual(result['status'], 'ok')
        self.assertEqual([r[3] for r in result['rows']],
            ['10.00%','17.86%','-8.33%','-5.00 个百分点','-20.00%'])
        self.assertIn('毛利减少2.50',result['lines'][0])
        self.assertIn('无法量化',result['lines'][1])
        self.assertEqual(sum('补查' in s for s in result['trace']),1)

    def test_citation_closure(self):
        for report in REPORTS:
            for q in SAMPLES:
                r = ask(q, report['company'])
                refs = set(re.findall('[FTR][0-9]+',str(r['lines'])+str(r['rows'])))
                self.assertEqual(refs,{s[0] for s in r['evidence']})
                for ref,pg,section,quote in r['evidence']:
                    if not ref.startswith('F'):
                        self.assertIn([pg,section,quote],report['text'])

    def test_report_not_yet_visible(self):
        result=ask(SAMPLES[0],as_of='2025-04-17')
        self.assertEqual(result['status'],'unavailable')
        self.assertFalse(result['rows'] or result['evidence'])
        self.assertNotIn('report',result)
        self.assertEqual(ask('营业收入',as_of='2025-04-18')['status'],'ok')

    def test_new_and_conflicting_versions(self):
        r = copy.deepcopy(REPORTS[0])
        r.update(disclosed='2025-05-01',version='v2')
        r['rows']['营业收入'][1]='120'
        data = REPORTS + [r]
        self.assertEqual(ask('营收',as_of='2025-04-20',reports=data)['rows'][0][2], '110.00 亿')
        self.assertEqual(ask('营收',as_of='2025-05-01',reports=data)['rows'][0][2], '120.00 亿')
        r['disclosed']='2025-04-18'
        self.assertEqual(ask('营收',reports=data)['status'],'conflict')

    def test_non_positive_base(self):
        for base in [0,-5]:
            self.assertIn('差额',change(D(base),D(1)))
        data=copy.deepcopy(REPORTS)
        data[0]['rows']['营业收入'][0]='0'
        self.assertEqual(ask('毛利率',reports=data)['rows'][0][1],'无法计算')

    def test_units_and_premise(self):
        r=ask(SAMPLES[0],'青屿设备')
        self.assertEqual(r['rows'][0][2],'60.00 亿')
        self.assertIn('不符合',r['lines'][0])
        self.assertNotIn('原料',str(r))

    def test_no_evidence(self):
        r=ask(SAMPLES[0],'岚石科技')
        self.assertEqual(r['status'],'partial')
        self.assertIn('不推断',r['lines'][-1])
        self.assertNotIn('采购价格',str(r))

    def test_missing_cost(self):
        data=copy.deepcopy(REPORTS)
        del data[0]['rows']['营业成本']
        r=ask(SAMPLES[0],reports=data)
        self.assertEqual(r['status'],'partial')
        self.assertEqual([row[0] for row in r['rows']],['营业收入','归母净利润'])

    def test_routing(self):
        self.assertEqual(ask('风险')['intent'],'risk')
        self.assertFalse(ask('风险')['rows'])
        self.assertEqual(len(ask('营业成本是多少')['evidence']),1)
        for q in ['净利润是多少','2022 年营收','青屿设备营收','这家公司怎样','今年营收']:
            self.assertEqual(ask(q)['status'],'clarify')
        for q in ['买入吗','帮我下单','扣非净利润','单季营收']:
            self.assertEqual(ask(q)['status'],'unsupported')

    def test_mock_model_and_fallback(self):
        client=MagicMock()
        message=SimpleNamespace(content='metric')
        client.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)])
        fake=SimpleNamespace(OpenAI=MagicMock(return_value=client))
        with patch.dict(sys.modules,{'openai':fake}),patch.dict(os.environ,{'FIN_API_KEY':'fake','FIN_MODEL':'fake'}):
            self.assertIn('模型分类',ask('营收')['trace'])
            message.content='other'
            self.assertIn('切回本地规则',str(ask('营收')['trace']))
            client.chat.completions.create.side_effect=TimeoutError()
            self.assertEqual(ask(SAMPLES[0])['intent'],'why')

    def test_local_service(self):
        with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                conn=HTTPConnection('127.0.0.1',server.server_port,timeout=4)
                conn.request('GET','/')
                html=conn.getresponse().read().decode()
                self.assertIn('财报研究台',html)
                self.assertNotIn('__CONFIG__',html)
                for request,code in [({'question':SAMPLES[0]},200),({'question':'营收','as_of':'x'},400),({'question':[]},400)]:
                    conn.request('POST','/v1/ask',json.dumps(request),{'Content-Type':'application/json'})
                    res=conn.getresponse()
                    self.assertEqual(res.status,code)
                    obj=json.loads(res.read())
                    if code==200:
                        self.assertEqual(obj['intent'],'why')
                conn.close()
            finally:
                server.shutdown()
                thread.join()



@patch.dict(os.environ, {'FIN_MODEL':'', 'FIN_API_KEY':''})
class WorkbookTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'模拟财报模板.xlsx'
        self.path.write_bytes(BOOK.read_bytes())
        self.catalog = Catalog(self.path)
        self.addCleanup(self.catalog.close)

    def edit(self, changes):
        """改动副本中的输入格，故意保留原公式缓存，验证服务确实独立计算。"""
        from zipfile import ZipFile, ZIP_DEFLATED
        from xml.etree import ElementTree as ET
        from ingest import NS
        with ZipFile(self.path) as z:
            entries = {name:z.read(name) for name in z.namelist()}
        key = 'xl/worksheets/sheet1.xml'
        root = ET.fromstring(entries[key])
        for ref, value in changes.items():
            c = root.find(f'.//{NS}c[@r="{ref}"]')
            for item in list(c):
                c.remove(item)
            if isinstance(value,str):
                c.set('t','inlineStr')
                ET.SubElement(ET.SubElement(c,NS+'is'),NS+'t').text=value
            else:
                c.set('t','n')
                ET.SubElement(c,NS+'v').text=str(value)
        entries[key] = ET.tostring(root, encoding='utf-8')
        with ZipFile(self.path,'w',ZIP_DEFLATED) as z:
            for name,data in entries.items():
                z.writestr(name,data)

    def test_api_round_trip(self):
        with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            server.catalog = self.catalog
            thread = threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            def post(reload=False, code=200):
                conn = HTTPConnection('127.0.0.1',server.server_port,timeout=4)
                try:
                    payload = {} if reload else dict(question=SAMPLES[0],company='澄川制造',year=2024,as_of='2025-05-01')
                    conn.request('POST','/v1/reload' if reload else '/v1/ask',json.dumps(payload),{'Content-Type':'application/json'})
                    res=conn.getresponse()
                    data=json.loads(res.read())
                    self.assertEqual(res.status,code,data)
                    return data
                finally:
                    conn.close()
            try:
                before = post()
                self.assertEqual(before['rows'][3][2],'25.00%')
                self.assertEqual(before['locations']['T1'],'澄川制造_2024!C17')
                quote='本期新增运输费用推高营业成本。'
                self.edit({'C10':88,'C17':quote})
                self.assertEqual(post()['revision'],before['revision'])
                reload_meta=post(True)
                after=post()
                self.assertNotEqual(before['revision'],after['revision'])
                self.assertEqual(reload_meta['revision'],after['revision'])
                self.assertEqual(after['rows'][3][2:4],['20.00%','-10.00 个百分点'])
                self.assertEqual(after['locations']['F2'],'澄川制造_2024!B10:C10')
                self.assertIn(quote,after['lines'][-1])
                self.assertNotIn('采购价格',str(after))
                self.edit({'C10':'无效数据'})
                self.assertIn('C10',post(True,422)['error'])
                self.assertEqual(post(),after)
            finally:
                server.shutdown()
                thread.join()

    def test_unrelated_section_and_report_are_excluded(self):
        risk=query('有哪些汇率风险？',catalog=self.catalog)
        self.assertEqual(len(risk['evidence']),1)
        self.assertEqual(risk['locations']['R1'],'澄川制造_2024!C22')
        self.assertEqual(query(SAMPLES[0],'岚石科技',catalog=self.catalog)['status'],'partial')
        self.assertIn('不符合',query(SAMPLES[0],'青屿设备',catalog=self.catalog)['lines'][0])
        self.assertEqual(query('营收',year=2023,catalog=self.catalog)['rows'][0][2],'100.00 亿')
        self.assertEqual(query('营收',as_of='2025-03-01',catalog=self.catalog)['status'],'unavailable')

    def test_query_is_readonly_and_keeps_snapshot(self):
        import sqlite3
        db,meta=self.catalog.connect()
        self.addCleanup(db.close)
        with self.assertRaises(sqlite3.OperationalError):
            db.execute('DELETE FROM report')
        self.edit({'C9':123})
        self.catalog.refresh()
        self.assertNotEqual(meta['revision'],self.catalog.meta['revision'])
        self.assertEqual(db.execute('SELECT current FROM fact WHERE rid=0 AND item=?',('营业收入',)).fetchone()[0],'110')
        self.assertEqual(query('营收',catalog=self.catalog)['rows'][0][2],'123.00 亿')

    def test_reject_wrong_header_and_unpaired_page(self):
        for ref,value in [('B8','报告期'),('C17',''),('B5','美元'),('B4','2024-12-01')]:
            self.path.write_bytes(BOOK.read_bytes())
            self.edit({ref:value})
            with self.assertRaises(ValueError):
                self.catalog.refresh()

    def test_unverified_quote_is_blocked(self):
        with patch('agent.search',return_value=[(24,'不是财报中的原句')]):
            r=query(SAMPLES[0],catalog=self.catalog)
            self.assertEqual(r['status'],'conflict')
            self.assertFalse(r['evidence'] or r['rows'])
            self.assertNotIn('不是财报中的原句',str(r))


if __name__=='__main__':
    unittest.main()
