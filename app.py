"""运行 python app.py 启动本机网页。仅供本地使用，不要公开到网络。"""
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Timer
from datetime import date
from agent import SAMPLES, ask, default_catalog

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>核页 · 财报研究台</title>
<style>
:root{color-scheme:light;--ink:#142e43;--sea:#006c61;--line:#c5d5da;--soft:#f2f6f7;--mute:#486177}
*{box-sizing:border-box}body{margin:0;color:var(--ink);font:16px/1.7 'Microsoft YaHei','PingFang SC',sans-serif}main,header{width:min(1190px,93%);margin:auto}header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;border-bottom:3px solid var(--ink);padding:24px 0 16px;gap:8px}h1{font:700 29px SimSun,serif;margin:0}small,.hint,details{color:var(--mute);font-size:14px}header b{font-size:14px;color:#904613;background:#fff2df;padding:3px 11px}form{margin-top:24px}.filters,.question,.examples{display:flex;flex-wrap:wrap;gap:12px;align-items:center}label{font-size:14px;color:var(--mute)}button,input,select{font:inherit;color:var(--ink);border:1px solid var(--line);border-radius:3px;background:white;padding:7px 10px}button,select{cursor:pointer}select,input[type=date]{margin-left:7px}.question{margin:16px 0 8px;gap:0}#q{font-size:18px;flex:1;min-width:0;padding:13px;border:1px solid var(--sea);border-radius:3px 0 0 3px}#submit{font-size:18px;background:var(--sea);color:white;padding:13px 22px;border:1px solid var(--sea);border-radius:0 3px 3px 0}#submit:disabled{opacity:.6}.examples button{font-size:14px;color:var(--sea);border:0;background:none;padding:2px 0;text-decoration:underline;text-underline-offset:4px}.examples{gap:4px 20px}button:hover{filter:brightness(.85)}:focus-visible{outline:3px solid #c47816;outline-offset:3px}.spread{display:grid;grid-template-columns:1.75fr 1fr;gap:32px;margin-top:24px;border-top:1px solid var(--line);padding:22px 0 40px}section,aside{min-width:0}aside{background:var(--soft);padding:20px 24px;align-self:start}h2{font-size:21px;margin:0 0 9px}#report{font-size:14px;color:var(--mute)}p{margin:12px 0}.scroll{overflow:auto}table{width:100%;margin:16px 0;border-collapse:collapse;white-space:nowrap;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid var(--line);padding:10px 8px}th{font-size:14px;background:var(--ink);color:white}td:first-child,th:first-child{text-align:left}td:last-child{color:var(--sea);font-size:14px}article{padding:14px 0;border-top:1px solid var(--line);font-size:15px}article:first-child{margin-top:15px}article b{color:var(--sea);font-size:14px}article p{margin:5px 0 0}summary{cursor:pointer;font-weight:bold}details{border-top:1px solid var(--line);padding:12px 0;margin-top:18px}#status{color:var(--sea);font-size:14px;margin-left:12px;font-weight:400}.hint{margin:7px 0}#mode{font-size:14px;color:var(--mute)}
@media(max-width:900px){.spread{grid-template-columns:1fr;gap:12px}.filters{gap:6px}#submit{padding:13px 10px}#q,#submit{font-size:16px}td,th{padding:7px 6px}h1{font-size:24px}}
.ledger{display:flex;flex-wrap:wrap;align-items:center;gap:6px 16px;background:var(--soft);padding:10px 14px;font-size:14px}.ledger button{margin-left:auto;color:var(--sea);border-color:var(--sea);font-weight:bold;padding:5px 12px}.ledger span{color:var(--mute)}#importNote{font-size:14px;color:#8b4513;overflow-wrap:anywhere}#importNote:not(:empty){padding:8px 0}.cell{display:block;color:var(--mute);font:14px/1.6 Consolas,'Microsoft YaHei',sans-serif;overflow-wrap:anywhere}.cite{padding:1px 5px;border:none;color:var(--sea);background:#e2f2ef;font-size:14px;margin:0 2px}article:focus{outline:2px solid var(--sea);outline-offset:3px;background:white}#sources p,#answer p{overflow-wrap:anywhere}#path{color:var(--sea)}
</style><header><h1>核页 · 财报研究台</h1><b>虚构企业与模拟数据，仅用于演示</b></header>
<main><div class="ledger"><strong id="filename"></strong><span id="batch"></span><button type="button" id="reload">重新导入</button></div><div role="status" id="importNote"></div><form id="ask"><div class="filters"><label>企业<select id="company"></select></label><label>报告年度<select id="year"></select></label><label>信息截止日<input type="date" id="cut" required></label><span id="mode"></span></div>
<div class="hint">修改同目录下的 Excel 模板后，保存并关闭文件，再点“重新导入”。仅查询所选企业。</div><div class="question"><input id="q" required maxlength="300" aria-label="财报问题" placeholder="只填写指标或问题，企业和日期在上方选择"><button id="submit">查年报</button></div><div class="examples" id="examples"></div></form>
<div class="spread"><section aria-live="polite"><h2>核算结果<span id="status"></span></h2><div id="report"></div><div class="scroll" id="grid"></div><div id="answer"></div><details><summary>查看调用路径与计算公式</summary><p id="path"></p>毛利 = 营业收入 − 营业成本。毛利率 = 毛利 ÷ 营业收入。金额同比 =（本期 − 上期）÷ 上期，基数非正时只列差额。通常显示两位小数，微小数值按有效位展示。</details></section><aside><h2>原始依据</h2><div class="hint">点表格中的编号可定位证据。下方标出工作表和单元格，页码为模拟页码。</div><div id="sources"></div></aside></div></main>
<script>
const $=id=>document.getElementById(id), config=__CONFIG__;
function add(parent,tag,text){const e=document.createElement(tag);e.textContent=text;parent.appendChild(e);return e}
function setYears(old){
  $('year').replaceChildren();
  for(const y of config.years[$('company').value]||[])add($('year'),'option',y);
  if(Array.from($('year').options).some(o=>o.value===old))$('year').value=old;
}
function setCatalog(data){
  const company=$('company').value||'澄川制造',year=$('year').value;
  Object.assign(config,data);
  $('company').replaceChildren();
  for(const c of config.companies)add($('company'),'option',c);
  if(config.companies.includes(company))$('company').value=company;
  setYears(year);
  $('filename').textContent=config.filename;
  $('batch').textContent=`${config.count} 份年报，${config.passages} 段原文 · 批次 ${config.revision}`;
}
setCatalog(config);
$('company').addEventListener('change',()=>setYears($('year').value));
$('cut').value=config.date;$('q').value=config.samples[0];
$('mode').textContent=config.model?'已启用外部意图分类，提交后会发送问题文本':'本地规则模式 · 数据不出本机';
for(const sample of config.samples){const b=add($('examples'),'button',sample);b.type='button';b.onclick=()=>{$('q').value=sample;$('ask').requestSubmit()}}
let token=0;
function clearResult(){for(const id of ['grid','answer','sources','path','report','status'])$(id).replaceChildren()}
function show(r){clearResult();
if(r.revision!==config.revision){$('status').textContent='模板已在另一窗口更新，请刷新页面。';return}
$('report').textContent=r.report||'';$('status').textContent=({ok:'已返回',partial:'部分可核实',clarify:'需要确认',unavailable:'暂无数据',conflict:'版本冲突',unsupported:'超出范围'})[r.status];
if(r.rows.length){const table=add($('grid'),'table',''),head=table.createTHead().insertRow();for(const t of ['项目',r.year-1+' 年',r.year+' 年','同比变化','依据'])add(head,'th',t);const body=table.createTBody();for(const row of r.rows){const tr=body.insertRow();for(const t of row.slice(0,4))add(tr,'td',t);
const refs=add(tr,'td','');for(const code of row[4].split(', ')){
const b=add(refs,'button',code);b.className='cite';b.type='button';b.title=r.locations[code];
b.onclick=()=>{const item=$('ref'+code);if(item){item.focus();item.scrollIntoView({block:'nearest'})}}}
}}
for(const t of r.lines)add($('answer'),'p',t);for(const [id,p,sec,t] of r.evidence){const a=add($('sources'),'article','');a.id='ref'+id;a.tabIndex=-1;add(a,'b',`[${id}] 第 ${p} 页 · ${sec}`);add(a,'span',r.locations[id]).className='cell';add(a,'p',t)}if(!r.evidence.length)add($('sources'),'p','本次没有引用材料。');$('path').textContent=r.trace.join(' → ')}
$('ask').onsubmit=async e=>{e.preventDefault();const n=++token;clearResult();$('status').textContent='正在核对…';$('submit').disabled=true;
try{const resp=await fetch('/v1/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({company:$('company').value,year:Number($('year').value),as_of:$('cut').value,question:$('q').value})});if(!resp.ok)throw Error();const data=await resp.json();if(n===token)show(data)}catch(err){if(n===token)$('status').textContent='查询失败，请检查本地服务及日期格式。'}finally{if(n===token)$('submit').disabled=false}};
for(const id of ['company','year','cut','q'])$(id).addEventListener('input',()=>{token++;clearResult();$('submit').disabled=false;$('status').textContent='条件已变化，请重新查询'});
$('reload').onclick=async()=>{
  ++token;clearResult();$('submit').disabled=true;$('reload').disabled=true;
  $('importNote').textContent='正在读取并校验同目录中的模板…';
  try{
    const response=await fetch('/v1/reload',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
    const data=await response.json();
    if(!response.ok){$('importNote').textContent=(data.error||'导入失败')+'。保留上一批数据，请修正模板后重试。';return}
    const changed=config.revision!==data.revision;
    setCatalog(data);
    $('importNote').textContent=changed?'已切换到新批次。':'导入成功，模板内容未变化。';
    if(config.model){$('status').textContent='请重新提交问题';return}
    if($('q').value.trim()){$('submit').disabled=false;$('ask').requestSubmit()}
  }catch(err){$('importNote').textContent='未收到导入结果，请检查服务并刷新页面。'}
  finally{$('reload').disabled=false;if(!$('status').textContent.includes('正在核对'))$('submit').disabled=false}
};
if(!config.model)$('ask').requestSubmit();
</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, code=200, mime='application/json'):
        raw=body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def local(self):
        allowed={f'{name}:{self.server.server_port}' for name in ('127.0.0.1','localhost')}
        host=self.headers.get('Host')
        return host in allowed and self.headers.get('Origin') in (None, 'http://'+host)

    @property
    def catalog(self):
        if not hasattr(self.server, 'catalog'):
            self.server.catalog = default_catalog()
        return self.server.catalog

    def do_GET(self):
        if not self.local() or self.path!='/':
            return self.reply('{}',404)
        config=dict(**self.catalog.meta,
                    samples=SAMPLES,date=date.today().isoformat(),model=bool(os.getenv('FIN_API_KEY') and os.getenv('FIN_MODEL')))
        self.reply(PAGE.replace('__CONFIG__',json.dumps(config).replace('<',r'\u003c')),mime='text/html')

    def do_POST(self):
        if not self.local() or self.path not in ('/v1/ask','/v1/reload'):
            return self.reply('{}',403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=8192 or self.headers.get_content_type()!='application/json':
                return self.reply('{}',400)
            payload=json.loads(self.rfile.read(size))
            if self.path=='/v1/reload':
                if payload!={}:
                    return self.reply('{}',400)
                try:
                    meta = self.catalog.refresh()
                except ValueError as exc:
                    return self.reply(json.dumps({'error':str(exc)},ensure_ascii=False),422)
                except OSError:
                    return self.reply(json.dumps({'error':'无法读取模板，请核对文件名并关闭 Excel'}),422)
                return self.reply(json.dumps(meta,ensure_ascii=False))
            if not isinstance(payload,dict) or not isinstance(payload.get('question'),str):
                return self.reply('{}',400)
            year=payload.get('year',2024)
            company=payload.get('company','澄川制造')
            if type(year)!=int or not 1900<=year<=2100 or company not in self.catalog.meta['companies']:
                return self.reply('{}',400)
            result=ask(payload['question'],company,year,payload.get('as_of'),catalog=self.catalog)
        except (ValueError,TypeError):
            return self.reply('{}',400)
        self.reply(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',8765), Handler) as server:
        try:
            server.catalog = default_catalog()
        except (ValueError,OSError) as exc:
            raise SystemExit(f'模板导入失败，修正后再启动：{exc}') from exc
        print('已导入',server.catalog.meta['count'],'份模拟年报，批次',server.catalog.meta['revision'])
        url='http://127.0.0.1:8765/'
        print('财报研究台：'+url+'   按 Ctrl+C 停止。')
        Timer(0.7,webbrowser.open,args=[url]).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.catalog.close()
