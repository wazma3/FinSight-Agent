"""Docker HTTP adapter. Services share a PostgreSQL-backed job store."""
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
import os
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field

from agent import ask
from ingest import BOOK
from research.engine import render
from research.store import Store, Conflict

PAGE=Path(__file__).with_name('desk.html')
store=Store()


@asynccontextmanager
async def lifespan(app):
    store.init()
    try:
        store.info()
    except LookupError:
        store.ingest(BOOK,initial=True)
    yield


app=FastAPI(title='FinSight Research',version='5.0',lifespan=lifespan,docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])


@app.middleware('http')
async def local(request:Request,call_next):
    if request.method=='POST':
        origin=request.headers.get('origin')
        length=request.headers.get('content-length','')
        if origin and origin!='http://'+request.headers.get('host',''):
            return JSONResponse({'detail':'不允许跨域写入'},403)
        if not length.isdecimal() or len(length)>6 or int(length)>16384:
            return JSONResponse({'detail':'请求体过大或缺少长度'},413)
        if request.headers.get('content-type','').split(';')[0]!='application/json':
            return JSONResponse({'detail':'需要 JSON 请求'},415)
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Content-Security-Policy']="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
    return response


@app.exception_handler(Conflict)
async def conflict(request,exc):
    return JSONResponse({'detail':str(exc)},409)


@app.exception_handler(LookupError)
async def missing(request,exc):
    return JSONResponse({'detail':'找不到任务或数据批次'},404)


@app.exception_handler(ValueError)
async def invalid(request,exc):
    return JSONResponse({'detail':str(exc)},422)


@app.get('/',response_class=HTMLResponse)
def home():
    return PAGE.read_text(encoding='utf-8')


@app.get('/healthz')
def health():
    with store.tx() as sql:
        if not sql('SELECT 1 FROM active_batch WHERE singleton=1').fetchone():
            raise HTTPException(503,'等待数据导入')
    return {'status':'ok'}


@app.get('/v1/catalog')
def catalog():
    return store.info()


@app.post('/v1/reload')
def reload_book():
    try:
        return store.ingest(BOOK)
    except OSError:
        raise HTTPException(422,'请检查挂载的模拟财报模板，原批次仍可查询') from None


class ResearchRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    companies:list[str]=Field(min_length=2,max_length=6)
    year:int
    as_of:str
    focus:str=Field(default='full',pattern='^(full|risk|margin|auto|agent|team)$',description='team: scoped parallel analysis and review; agent: bounded multi-turn tools; auto: one-shot classifier')
    question:str=Field(default='',max_length=240)


class SingleRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    company:str
    year:int=Field(ge=1900,le=2100)
    as_of:str
    question:str=Field(min_length=1,max_length=300)


@app.post('/v1/ask')
def single(body:SingleRequest):
    revision,reports=store.current()
    if body.company not in {r['company'] for r in reports}:
        raise ValueError('未知公司')
    if date.fromisoformat(body.as_of).isoformat()!=body.as_of:
        raise ValueError('截止日格式无效')
    if os.getenv('FIN_API_KEY') and os.getenv('FIN_MODEL') and not os.getenv('FIN_BASE_URL'):
        raise HTTPException(503,'请先配置完整的模型服务地址')
    result=ask(body.question,body.company,body.year,body.as_of,reports)
    result['revision']=revision
    return result


@app.post('/v1/runs',status_code=202)
def submit(body:ResearchRequest,idempotency_key:str|None=Header(default=None),x_revision:str|None=Header(default=None)):
    return {'id':store.submit(body.model_dump(),idempotency_key,x_revision)}


@app.get('/v1/runs')
def history():
    return store.recent()


@app.get('/v1/runs/{key}')
def replay(key:UUID):
    return store.get(key.hex)


@app.get('/v1/runs/{key}/report',response_class=PlainTextResponse)
def download(key:UUID):
    task=store.get(key.hex)
    if task['state']!='done':
        raise Conflict('报告尚未完成')
    return PlainTextResponse(render(task['result']),headers={'Content-Disposition':f'attachment; filename="FinSight-{key.hex[:10]}.txt"'})


class FollowUp(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    question:str=Field(min_length=1,max_length=240)


class Note(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    company:str
    note:str=Field(max_length=500)
    stamp:str


@app.get('/v1/runs/{key}/thread')
def thread(key:UUID):
    return store.thread(key.hex)


@app.post('/v1/runs/{key}/preview')
def preview(key:UUID,body:FollowUp):
    return store.follow(key.hex,body.model_dump(),preview=True)


@app.post('/v1/runs/{key}/follow',status_code=202)
def follow(key:UUID,body:FollowUp,idempotency_key:str|None=Header(default=None)):
    return {'id':store.follow(key.hex,body.model_dump(),idempotency_key)}


@app.get('/v1/profiles')
def profiles():
    return store.tracked()


@app.get('/v1/profile')
def profile(company:str):
    return store.profile(company)


@app.post('/v1/notes')
def save_note(body:Note):
    return store.save_note(body.model_dump())
