"""Durable jobs + immutable parsed workbook snapshots. PostgreSQL in Compose, SQLite in local mode."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ingest import parse_book
from research.engine import validate
from research.context import resolve, MAX_DEPTH
from research.supplements import attach
from research.planner import configured, MAX_ROUNDS

DDL = (
    'CREATE TABLE IF NOT EXISTS batches (revision TEXT PRIMARY KEY, payload TEXT NOT NULL)',
    'CREATE TABLE IF NOT EXISTS active_batch (singleton INTEGER PRIMARY KEY, revision TEXT NOT NULL REFERENCES batches(revision))',
    '''CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY, idem TEXT UNIQUE, revision TEXT NOT NULL REFERENCES batches(revision),
        request TEXT NOT NULL, state TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0, lease DOUBLE PRECISION, owner TEXT,
        result TEXT, error TEXT, finished DOUBLE PRECISION)''',
    'CREATE INDEX IF NOT EXISTS runs_queue ON runs(state, created)',
    'CREATE INDEX IF NOT EXISTS runs_history ON runs(created DESC)',
    '''CREATE TABLE IF NOT EXISTS research_turns (
        run_id TEXT PRIMARY KEY REFERENCES runs(id), parent_id TEXT NOT NULL REFERENCES runs(id),
        root_id TEXT NOT NULL REFERENCES runs(id), frame TEXT NOT NULL, token TEXT UNIQUE)''',
    'CREATE INDEX IF NOT EXISTS turn_parent ON research_turns(parent_id)',
    '''CREATE TABLE IF NOT EXISTS company_runs (
        run_id TEXT NOT NULL REFERENCES runs(id), company TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
        PRIMARY KEY(run_id,company))''',
    'CREATE INDEX IF NOT EXISTS company_recent ON company_runs(company,created DESC)',
    '''CREATE TABLE IF NOT EXISTS research_notes (
        company TEXT PRIMARY KEY, note TEXT NOT NULL, stamp TEXT NOT NULL, updated DOUBLE PRECISION NOT NULL)''',
)


class Conflict(Exception):
    pass


def encode(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


class Store:
    def __init__(self, path=None):
        self.pg = path is None
        self.path = path

    @contextmanager
    def tx(self,write=False):
        if self.pg:
            import psycopg
            from psycopg.rows import dict_row
            conn=psycopg.connect(connect_timeout=5,row_factory=dict_row,options='-c statement_timeout=15000')
        else:
            conn=sqlite3.connect(self.path,timeout=10)
            conn.row_factory=sqlite3.Row
            conn.execute('PRAGMA foreign_keys=ON')
        try:
            if not self.pg:
                conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            def sql(query,args=()):
                return conn.execute(query.replace('?', '%s') if self.pg else query,args)
            yield sql
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init(self):
        with self.tx(True) as sql:
            if self.pg:
                sql('SELECT pg_advisory_xact_lock(8826101)')
            for stmt in DDL:
                sql(stmt)
            # Idempotently index pre-V5 runs without changing any immutable report or job.
            cursor=''
            while True:
                rows=sql('''SELECT id,request,created FROM runs r WHERE r.id>? AND NOT EXISTS
                         (SELECT 1 FROM company_runs c WHERE c.run_id=r.id) ORDER BY r.id LIMIT 100''',(cursor,)).fetchall()
                if not rows:
                    break
                for row in rows:
                    self._index(sql,row['id'],json.loads(row['request']),row['created'])
                cursor=rows[-1]['id']

    @staticmethod
    def _index(sql,key,data,created):
        for company in data['companies']:
            sql('INSERT INTO company_runs(run_id,company,created) VALUES(?,?,?) ON CONFLICT DO NOTHING',
                (key,company,created))

    def ingest(self,path,initial=False):
        path=Path(path)
        if path.stat().st_size>8*1024*1024:
            raise ValueError('模板文件不能超过 8 MB')
        raw=path.read_bytes()
        reports=parse_book(raw)
        supplements=path.parent/'supplements'
        revision=attach(reports,supplements,raw)
        with self.tx(True) as sql:
            sql('INSERT INTO batches(revision,payload) VALUES(?,?) ON CONFLICT(revision) DO NOTHING',
                (revision,encode(reports)))
            action='NOTHING' if initial else 'UPDATE SET revision=excluded.revision'
            sql('INSERT INTO active_batch(singleton,revision) VALUES(1,?) ON CONFLICT(singleton) DO '+action,(revision,))
        return self.info()

    def current(self):
        with self.tx() as sql:
            row=sql('SELECT a.revision,b.payload FROM active_batch a JOIN batches b ON a.revision=b.revision WHERE a.singleton=1').fetchone()
            if not row:
                raise LookupError('未导入模板')
            return row['revision'],json.loads(row['payload'])

    def info(self):
        rev,records=self.current()
        return dict(revision=rev,companies=list(dict.fromkeys(r['company'] for r in records)),
                    years=sorted({r['year'] for r in records},reverse=True),count=len(records),
                    pdf_parents=sum(len(r.get('pdf',{})) for r in records),
                    model=configured(),agent_max_rounds=MAX_ROUNDS)

    def submit(self,data,idem=None,expected=None):
        if idem is not None and (not isinstance(idem,str) or not 1<=len(idem)<=100):
            raise ValueError('幂等键长度须为 1 至 100')
        if not isinstance(data,dict):
            raise ValueError('任务必须是 JSON 对象')
        if isinstance(data.get('question'),str):
            data=dict(data,question=data['question'].strip())
        with self.tx(True) as sql:
            if idem:
                previous=sql('SELECT id,request FROM runs WHERE idem=?',(idem,)).fetchone()
                if previous:
                    old=json.loads(previous['request'])
                    if encode(dict({'question':'','focus':'full'},**data))!=encode(old):
                        raise Conflict('幂等键已用于不同任务')
                    return previous['id']
            batch=sql('SELECT a.revision,b.payload FROM active_batch a JOIN batches b ON a.revision=b.revision WHERE a.singleton=1').fetchone()
            if not batch:
                raise LookupError('未导入模板')
            if expected and batch['revision']!=expected:
                raise Conflict('工作簿已更新，请刷新页面并核对选项')
            data=validate(data,{r['company'] for r in json.loads(batch['payload'])})
            key=uuid.uuid4().hex
            created=time.time()
            sql('''INSERT INTO runs(id,idem,revision,request,state,created) VALUES(?,?,?,?,?,?)
                   ON CONFLICT(idem) DO NOTHING''',(key,idem,batch['revision'],encode(data),'queued',created))
            if idem:
                row=sql('SELECT id,request FROM runs WHERE idem=?',(idem,)).fetchone()
                if row['request']!=encode(data):
                    raise Conflict('幂等键已用于不同任务')
                if row['id']!=key:
                    return row['id']
            self._index(sql,key,data,created)
            return key

    def claim(self,seconds=120):
        with self.tx(True) as sql:
            now=time.time()
            sql("""UPDATE runs SET state='failed',finished=?,owner=NULL,error='超过重试次数'
                   WHERE state='running' AND lease<? AND attempts>=3""",(now,now))
            lock=' FOR UPDATE SKIP LOCKED' if self.pg else ''
            row=sql("""SELECT id,revision,request FROM runs WHERE state='queued' OR
                    (state='running' AND lease<? AND attempts<3) ORDER BY created LIMIT 1"""+lock,(now,)).fetchone()
            if not row:
                return None
            owner=uuid.uuid4().hex
            sql("UPDATE runs SET owner=?, lease=?,state='running',attempts=attempts+1 WHERE id=?",
                (owner,now+seconds,row['id']))
            snap=sql('SELECT payload FROM batches WHERE revision=?',(row['revision'],)).fetchone()
            turn=sql('SELECT frame FROM research_turns WHERE run_id=?',(row['id'],)).fetchone()
            return dict(id=row['id'],owner=owner,request=json.loads(row['request']),revision=row['revision'],
                        snapshot=json.loads(snap['payload']),context=json.loads(turn['frame']) if turn else None)

    def finish(self,job,result=None,error=None):
        with self.tx(True) as sql:
            updated=sql("""UPDATE runs SET state=?,result=?,error=?,finished=?,owner=NULL,lease=NULL
                 WHERE id=? AND owner=? AND state='running' AND lease>=?""",
                 ('failed' if error else 'done',encode(result) if result else None,error,time.time(),job['id'],job['owner'],time.time()))
            return updated.rowcount==1

    def get(self,key):
        with self.tx() as sql:
            row=sql('SELECT id,revision,request,state,created,finished,attempts,result,error FROM runs WHERE id=?',(key,)).fetchone()
            if not row:
                raise LookupError('找不到任务')
            return dict(dict(row),request=json.loads(row['request']),result=json.loads(row['result']) if row['result'] else None)

    def recent(self):
        with self.tx() as sql:
            rows=sql('SELECT id,revision,request,state,created FROM runs ORDER BY created DESC LIMIT 25').fetchall()
            return [dict(dict(r),request=json.loads(r['request'])) for r in rows]

    def follow(self,parent_id,body,idem=None,*,preview=False):
        """Branch from a completed job. Only the server determines batch, time and company scope."""
        if not isinstance(body,dict) or set(body)!={'question'}:
            raise ValueError('追问只能包含 question')
        if idem is not None and (not isinstance(idem,str) or not 1<=len(idem)<=100):
            raise ValueError('幂等键长度须为 1 至 100')
        with self.tx(not preview) as sql:
            row=sql('''SELECT r.id,r.revision,r.state,r.request,r.result,t.frame,b.payload FROM runs r
                       JOIN batches b ON b.revision=r.revision LEFT JOIN research_turns t ON t.run_id=r.id
                       WHERE r.id=?''',(parent_id,)).fetchone()
            if not row:
                raise LookupError('未找到原报告')
            if row['state']!='done':
                raise Conflict('请等待原报告成功生成后再追问')
            parent=dict(row,request=json.loads(row['request']),result=json.loads(row['result']))
            prior=json.loads(row['frame']) if row['frame'] else None
            data,frame=resolve(parent,prior,body['question'],json.loads(row['payload']))
            if preview:
                return dict(request=data,revision=row['revision'],turn=frame['turn'],reason=frame['reason'],
                            inherited_topic=frame['inherited_topic'])
            key=uuid.uuid4().hex;created=time.time()
            sql('INSERT INTO runs(id,revision,request,state,created) VALUES(?,?,?,?,?)',
                (key,row['revision'],encode(data),'queued',created))
            inserted=sql('''INSERT INTO research_turns(run_id,parent_id,root_id,frame,token)
                            VALUES(?,?,?,?,?) ON CONFLICT(token) DO NOTHING''',
                         (key,parent_id,frame['root'],encode(frame),idem))
            if not inserted.rowcount:
                old=sql('SELECT run_id,frame FROM research_turns WHERE token=?',(idem,)).fetchone()
                if old['frame']!=encode(frame):
                    raise Conflict('幂等键已用于另一条追问')
                # This uncommitted provisional row is invisible to workers.
                sql('DELETE FROM runs WHERE id=?',(key,))
                return old['run_id']
            self._index(sql,key,data,created)
            return key

    def thread(self,key):
        """Read just this ancestry and its direct children; siblings never enter a model request."""
        def describe(row):
            req=json.loads(row['request'])
            frame=json.loads(row['frame']) if row['frame'] else None
            return dict(id=row['id'],state=row['state'],created=row['created'],year=req['year'],
                        companies=req['companies'],focus=req['focus'],turn=frame['turn'] if frame else 1,
                        question=frame['original'] if frame else req['question'])
        with self.tx() as sql:
            path=[]; cursor=key
            while cursor and len(path)<MAX_DEPTH:
                row=sql('''SELECT r.id,r.request,r.created,r.state,t.parent_id,t.frame FROM runs r
                           LEFT JOIN research_turns t ON t.run_id=r.id WHERE r.id=?''',(cursor,)).fetchone()
                if not row:
                    raise LookupError('未找到原报告')
                path.append(describe(row));cursor=row['parent_id']
            if cursor:
                raise Conflict('对话链异常，无法恢复')
            children=sql('''SELECT r.id,r.request,r.created,r.state,t.frame FROM research_turns t
                            JOIN runs r ON r.id=t.run_id WHERE t.parent_id=? ORDER BY r.created DESC LIMIT 25''',
                         (key,)).fetchall()
            return dict(path=path[::-1],children=[describe(row) for row in children])

    def tracked(self):
        with self.tx() as sql:
            return [r['company'] for r in sql('SELECT company FROM research_notes ORDER BY updated DESC').fetchall()]

    def profile(self,company):
        if not isinstance(company,str) or not company:
            raise ValueError('请选择一家企业')
        with self.tx() as sql:
            note=sql('SELECT note,stamp,updated FROM research_notes WHERE company=?',(company,)).fetchone()
            rows=sql('''SELECT r.id,r.created,r.request,r.revision,r.result FROM company_runs c
                        JOIN runs r ON r.id=c.run_id WHERE c.company=? AND r.state='done'
                        ORDER BY c.created DESC LIMIT 20''',(company,)).fetchall()
            if not note and not rows:
                current=sql('SELECT b.payload FROM batches b JOIN active_batch a ON a.revision=b.revision').fetchone()
                if not current or company not in {r['company'] for r in json.loads(current['payload'])}:
                    raise LookupError('没有该企业的研究档案')
            entries=[]
            for row in rows:
                result=json.loads(row['result']);req=result['request']
                item=next(i for i in result['items'] if i['company']==company)
                entries.append(dict(id=row['id'],year=req['year'],as_of=req['as_of'],created=row['created'],
                    revision=row['revision'],mode=result['mode'],status=item['status'],version=item.get('version'),
                    disclosed=item.get('disclosed'),margin=item['metrics'].get('毛利率'),
                    risks=[e['id'] for e in item['evidence'] if e['section']=='风险因素'],gaps=item['gaps']))
            return dict(company=company,entries=entries,**(dict(note) if note else dict(note='',stamp='',updated=None)))

    def save_note(self,body):
        # Notes are user preferences only. No path from this table to the planner or reports.
        if not isinstance(body,dict) or set(body)!={'company','note','stamp'} or not all(isinstance(s,str) for s in body.values()):
            raise ValueError('请提交企业、关注备注和版本')
        company,note,stamp=body['company'],body['note'].strip(),body['stamp']
        if not company or len(note)>500 or any(ord(c)<32 and c!='\n' for c in note):
            raise ValueError('请填写不超过 500 字的关注备注')
        with self.tx(True) as sql:
            current=sql('SELECT b.payload FROM batches b JOIN active_batch a ON a.revision=b.revision').fetchone()
            known=current and company in {r['company'] for r in json.loads(current['payload'])}
            if not known and not sql('SELECT 1 FROM company_runs WHERE company=? LIMIT 1',(company,)).fetchone() and not sql('SELECT 1 FROM research_notes WHERE company=?',(company,)).fetchone():
                raise LookupError('未找到企业')
            version=uuid.uuid4().hex
            if not note:
                changed=sql('DELETE FROM research_notes WHERE company=? AND stamp=?',(company,stamp))
            elif stamp:
                changed=sql('UPDATE research_notes SET note=?,stamp=?,updated=? WHERE company=? AND stamp=?',
                            (note,version,time.time(),company,stamp))
            else:
                changed=sql('INSERT INTO research_notes(company,note,stamp,updated) VALUES(?,?,?,?) ON CONFLICT DO NOTHING',
                            (company,note,version,time.time()))
            if not changed.rowcount:
                raise Conflict('备注已被修改或删除，请重新打开档案再编辑')
        return dict(company=company,note=note,stamp=version if note else '')
