"""Durable jobs + immutable parsed workbook snapshots. PostgreSQL in Compose, SQLite in local mode."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ingest import parse_book
from research.engine import validate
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
            sql('''INSERT INTO runs(id,idem,revision,request,state,created) VALUES(?,?,?,?,?,?)
                   ON CONFLICT(idem) DO NOTHING''',(key,idem,batch['revision'],encode(data),'queued',time.time()))
            if idem:
                row=sql('SELECT id,request FROM runs WHERE idem=?',(idem,)).fetchone()
                if row['request']!=encode(data):
                    raise Conflict('幂等键已用于不同任务')
                key=row['id']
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
            return dict(id=row['id'],owner=owner,request=json.loads(row['request']),revision=row['revision'],snapshot=json.loads(snap['payload']))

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
