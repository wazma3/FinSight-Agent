"""Offline equivalent of the research desk. Python 3.10+, no pip or Docker required."""
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit, parse_qs
import re
import webbrowser

from agent import ask
from ingest import BOOK
from research.engine import render
from research.store import Store,Conflict
from research.worker import serve


class Desk(BaseHTTPRequestHandler):
    def respond(self,value,status=200,mime='application/json',attachment=None):
        data=(json.dumps(value,ensure_ascii=False) if mime=='application/json' else value).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        if attachment:
            self.send_header('Content-Disposition',f'attachment; filename="FinSight-{attachment}.txt"')
        self.end_headers()
        self.wfile.write(data)

    def dispatch(self):
        host=self.headers.get('Host','')
        if host not in {f'{n}:{self.server.server_port}' for n in ('127.0.0.1','localhost')} or self.headers.get('Origin') not in (None,'http://'+host):
            return self.respond({'detail':'仅限本机访问'},403)
        s=self.server.store
        path=urlsplit(self.path).path
        if self.command=='GET':
            if path=='/':
                return self.respond(Path(__file__).with_name('desk.html').read_text(encoding='utf-8'),mime='text/html')
            if path=='/healthz':
                return self.respond({'status':'ok'})
            if path=='/v1/catalog':
                return self.respond(s.info())
            if path=='/v1/runs':
                return self.respond(s.recent())
            if path=='/v1/profiles':
                return self.respond(s.tracked())
            if path=='/v1/profile':
                names=parse_qs(urlsplit(self.path).query).get('company',[])
                if len(names)!=1:
                    raise ValueError('请选择一家企业')
                return self.respond(s.profile(names[0]))
            if path.startswith('/v1/runs/'):
                key=path.split('/')[3]
                if path==f'/v1/runs/{key}/thread':
                    return self.respond(s.thread(key))
                task=s.get(key)
                if path==f'/v1/runs/{key}':
                    return self.respond(task)
                if path==f'/v1/runs/{key}/report':
                    if task['state']!='done':
                        raise Conflict('报告尚未完成')
                    return self.respond(render(task['result']),mime='text/plain',attachment=task['id'][:10])
        else:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=16384 or self.headers.get_content_type()!='application/json':
                return self.respond({'detail':'需要 JSON 请求，最大 16KB'},400)
            data=json.loads(self.rfile.read(size))
            if not isinstance(data,dict):
                raise ValueError('需要 JSON 对象')
            if path=='/v1/reload':
                return self.respond(s.ingest(self.server.book))
            if path=='/v1/runs':
                key=s.submit(data,self.headers.get('Idempotency-Key'),self.headers.get('X-Revision'))
                return self.respond({'id':key},202)
            if path=='/v1/notes':
                return self.respond(s.save_note(data))
            match=re.fullmatch(r'/v1/runs/([a-f0-9]{32})/(preview|follow)',path)
            if match:
                key,action=match.groups()
                if action=='preview':
                    return self.respond(s.follow(key,data,preview=True))
                return self.respond({'id':s.follow(key,data,self.headers.get('Idempotency-Key'))},202)
            if path=='/v1/ask':
                revision,entries=s.current()
                if not isinstance(data.get('question'),str) or not isinstance(data.get('company'),str) or type(data.get('year')) is not int or not isinstance(data.get('as_of'),str):
                    raise ValueError('请填写公司、问题、截止日和年度')
                r=ask(data['question'],data['company'],data['year'],data['as_of'],entries)
                return self.respond(dict(r,revision=revision))
        return self.respond({'detail':'未找到接口'},404)

    def do_GET(self):
        try:
            self.dispatch()
        except Conflict as exc:
            self.respond({'detail':str(exc)},409)
        except LookupError:
            self.respond({'detail':'找不到任务'},404)
        except (ValueError,TypeError) as exc:
            self.respond({'detail':str(exc)},422)
        except OSError:
            self.respond({'detail':'模板文件不可用'},422)
    do_POST=do_GET


if __name__=='__main__':
    store=Store(BOOK.with_name('research.sqlite3'))
    store.init()
    try:
        store.ingest(BOOK)
    except (ValueError,OSError) as exc:
        raise SystemExit(f'模板导入失败：{exc}') from exc
    with ThreadingHTTPServer(('127.0.0.1',8766),Desk) as server:
        server.store,server.book=store,BOOK
        Thread(target=serve,args=(store,),daemon=True).start()
        url='http://127.0.0.1:8766/'
        print('FinSight 研究工作台：',url)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
