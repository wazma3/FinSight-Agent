"""只解析随项目提供的固定版式 .xlsx，不执行公式或外部链接。标准库即可运行。"""
import hashlib
import io
import posixpath
import re
import sqlite3
import threading
import uuid
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile, BadZipFile

BOOK = Path(__file__).with_name('模拟财报模板.xlsx')
UNITS = {'亿元': D(1), '万元': D('0.0001'), '元': D('0.00000001')}
KEYS = ('营业收入', '营业成本', '归母净利润')
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'


def _xml(z, name):
    data = z.read(name)
    if b'<!DOCTYPE' in data.upper() or b'<!ENTITY' in data.upper():
        raise ValueError('不支持包含自定义 XML 实体的工作簿')
    return ET.fromstring(data)


def _text(node):
    return ''.join(t.text or '' for t in node.iter(NS+'t'))


def _sheet(name, root, strings, epoch):
    cells = {c.attrib['r']: c for c in root.iter(NS+'c')}

    def get(ref, optional=False):
        c = cells.get(ref)
        v = ''
        if c is not None:
            if c.find(NS+'f') is not None or c.get('t') in ('e','b'):
                raise ValueError(f'{name}!{ref} 请填写常量，不接受公式、错误或布尔值')
            v = c.findtext(NS+'v') or ''
            if c.get('t') == 's':
                v = strings[int(v)]
            elif c.get('t') == 'inlineStr':
                v = _text(c)
        v = v.strip()
        if (not optional and not v) or len(v)>2000:
            raise ValueError(f'{name}!{ref} 为空或过长')
        return v

    def integer(ref, lo=1, hi=99999):
        v = get(ref)
        if not v.isdecimal() or len(v)>6 or not lo<=int(v)<=hi:
            raise ValueError(f'{name}!{ref} 需要 {lo} 至 {hi} 的整数')
        return int(v)

    def money(ref):
        v = get(ref)
        if not re.fullmatch(r'[+-]?\d{1,15}(?:\.\d{1,8})?',v):
            raise ValueError(f'{name}!{ref} 请填纯数字金额，最多 15 位整数和 8 位小数')
        return v

    labels = {'A3':'公司','C3':'报告年度','A4':'披露日期','C4':'版本','A5':'金额单位',
              'C5':'利润表页码','B8':'上年同期','C8':'报告期','C16':'原文摘录'}
    labels.update({'A'+str(i):k for i,k in enumerate(KEYS,9)})
    for ref, label in labels.items():
        if get(ref) != label:
            raise ValueError(f'{name}!{ref} 应为“{label}”，请保留模板布局')
    year = integer('D3',1900,2100)
    raw_date = get('B4')
    try:
        day = epoch+timedelta(days=int(raw_date)) if raw_date.isdecimal() else date.fromisoformat(raw_date)
        if day.year <= year:
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError(f'{name}!B4 披露日期应在报告年度结束后，例如 2025-04-18') from None
    if get('B5') not in UNITS:
        raise ValueError(f'{name}!B5 单位须为元、万元或亿元')
    if len(get('B3'))>48 or len(get('D4'))>24:
        raise ValueError(f'{name} 公司名或版本过长')
    r = dict(company=get('B3'),year=year,disclosed=day.isoformat(),version=get('D4'),
             scope='合并',unit=get('B5'),page=integer('D5'),sheet=name,rows={},text=[],refs=[])
    for i,k in enumerate(KEYS,9):
        r['rows'][k] = [money(f'B{i}'),money(f'C{i}')]
    for i in range(17,25):
        section = '经营讨论' if i<21 else '风险因素'
        if get(f'A{i}')!=section:
            raise ValueError(f'{name}!A{i} 应为{section}')
        page, quote = get(f'B{i}',True),get(f'C{i}',True)
        if bool(page)!=bool(quote):
            raise ValueError(f'{name}!B{i}:C{i} 页码和原文需同时填写或同时清空')
        if quote:
            r['text'].append([integer(f'B{i}'),section,quote])
            r['refs'].append(f'C{i}')
    return r


def parse_book(raw):
    try:
        with ZipFile(io.BytesIO(raw)) as z:
            if len(z.infolist())>1000 or sum(i.file_size for i in z.infolist())>32*1024*1024:
                raise ValueError('请将工作簿拆分为较小的文件')
            book = _xml(z,'xl/workbook.xml')
            props = book.find(NS+'workbookPr')
            epoch = date(1904,1,1) if props is not None and props.get('date1904') in ('1','true') else date(1899,12,30)
            targets = {x.get('Id'):x.get('Target') for x in _xml(z,'xl/_rels/workbook.xml.rels')
                       if x.get('Type','').endswith('/worksheet') and not x.get('TargetMode')=='External'}
            strings = [_text(n) for n in _xml(z,'xl/sharedStrings.xml')] if 'xl/sharedStrings.xml' in z.namelist() else []
            result = []
            seen = set()
            for tab in book.iter(NS+'sheet'):
                path = posixpath.normpath(posixpath.join('xl',targets[tab.attrib[REL]])).lstrip('/')
                if not path.startswith('xl/worksheets/'):
                    raise ValueError('工作表路径不是标准 Excel 格式')
                r = _sheet(tab.attrib['name'],_xml(z,path),strings,epoch)
                key = (r['company'],r['year'],r['disclosed'],r['version'])
                if key in seen:
                    raise ValueError(f"{r['sheet']} 公司、年度、披露日和版本重复")
                seen.add(key)
                result.append(r)
            if not result:
                raise ValueError('未找到财报工作表')
            return result
    except (ET.ParseError, KeyError, IndexError, BadZipFile, RuntimeError, TypeError) as exc:
        raise ValueError('请使用未加密、版式完整的 xlsx 文件') from exc


def load_db(reports, uri=':memory:'):
    db = sqlite3.connect(uri, uri=True, check_same_thread=False)
    try:
        db.executescript('''
        CREATE TABLE report(id INTEGER PRIMARY KEY, company TEXT, year INTEGER, disclosed TEXT,
            version TEXT, scope TEXT, unit TEXT, page INTEGER, sheet TEXT, UNIQUE(company,year,disclosed,version));
        CREATE TABLE fact(rid INTEGER, item TEXT, previous TEXT, current TEXT, PRIMARY KEY(rid,item));
        CREATE TABLE passage(rid INTEGER, page INTEGER, section TEXT, quote TEXT, cell TEXT);
        CREATE INDEX passage_scope ON passage(rid,section);
        ''')
        for i,r in enumerate(reports):
            db.execute('INSERT INTO report VALUES(?,?,?,?,?,?,?,?,?)', (i, *(r[k] for k in
                ('company','year','disclosed','version','scope','unit','page')),r.get('sheet','fixture')))
            for k,(a,b) in r['rows'].items():
                db.execute('INSERT INTO fact VALUES(?,?,?,?)',(i,k,a,b))
            for j,(p,sec,t) in enumerate(r['text']):
                refs = r.get('refs',[])
                db.execute('INSERT INTO passage VALUES(?,?,?,?,?)',(i,p,sec,t,refs[j] if j<len(refs) else ''))
        db.commit()
        db.execute('PRAGMA query_only=ON')
        return db
    except Exception:
        db.close()
        raise


class Catalog:
    """先构造独立内存库，再原子切换。已在执行的请求持有旧库连接。"""
    def __init__(self, path=BOOK):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.writer = threading.Lock()
        self.anchor = None
        self.refresh()

    def refresh(self):
        with self.writer:
            if self.path.stat().st_size>8*1024*1024:
                raise ValueError('模板文件不能超过 8 MB')
            raw = self.path.read_bytes()
            reports = parse_book(raw)
            uri = f'file:fin_{uuid.uuid4().hex}?mode=memory&cache=shared'
            db = load_db(reports,uri)
            years = {}
            for r in reports:
                years.setdefault(r['company'],set()).add(r['year'])
            meta = dict(companies=list(years),years={c:sorted(y,reverse=True) for c,y in years.items()},
                        count=len(reports),passages=sum(len(r['text']) for r in reports),
                        revision=hashlib.sha256(raw).hexdigest()[:10],filename=self.path.name)
            with self.lock:
                old = self.anchor
                self.anchor,self.uri,self.meta = db,uri,meta
                if old is not None:
                    old.close()
            return meta

    def connect(self):
        with self.lock:
            db = sqlite3.connect(self.uri,uri=True)
            db.execute('PRAGMA query_only=ON')
            return db,self.meta

    def close(self):
        with self.lock:
            self.anchor.close()


if __name__=='__main__':
    catalog = Catalog()
    print(catalog.meta)
    catalog.close()
