"""One allowlisted workflow, shared by the offline runner and LangGraph worker."""
from contextlib import closing
from copy import deepcopy
from datetime import date
from decimal import localcontext, Decimal
from functools import lru_cache
import os
import re
import time
from typing import TypedDict

import agent
from ingest import KEYS, UNITS, load_db
from research import planner, retrieval

FOCUS = {'full': '综合比较', 'margin': '毛利率比较', 'risk': '风险摘录'}
VERSION = 'research-v3.0'


def validate(data, companies, *, followup=False):
    if not isinstance(data, dict) or set(data) - {'companies','year','as_of','focus','question'}:
        raise ValueError('参数不符合投研任务格式')
    names = data.get('companies')
    if not isinstance(names,list) or not (1 if followup else 2) <= len(names) <= 6 or not all(isinstance(n,str) and n in companies for n in names):
        raise ValueError('请选择模板中 2 至 6 家企业')
    if len(set(names)) != len(names):
        raise ValueError('比较对象不能重复')
    y = data.get('year')
    if type(y) is not int or not 1900 <= y <= 2100:
        raise ValueError('报告年度无效')
    day = data.get('as_of')
    if not isinstance(day,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',day):
        raise ValueError('截止日格式应为 YYYY-MM-DD')
    try:
        date.fromisoformat(day)
    except ValueError:
        raise ValueError('截止日无效') from None
    focus = data.get('focus','full')
    q = data.get('question','')
    if not isinstance(focus,str) or focus not in (*FOCUS,'auto','agent','team') or not isinstance(q,str) or len(q)>240:
        raise ValueError('任务类型错误或问题过长')
    if focus not in ('agent','auto','team') and q.strip():
        raise ValueError('请选择协作投研、多轮投研或单次问题分类后再填写问题')
    if focus in ('agent','auto','team') and not q.strip():
        raise ValueError('请填写比较问题')
    if any(ord(c)<32 for c in q) or re.search('荐股|下单|买入|卖出|预测|估值|股价|持仓|涨跌|季度|季报|单季|现金流|负债|扣非|净利率|环比|截至|截止|哪.*值得买',q):
        raise ValueError('仅支持所选年度的经营比较、毛利率与风险，不处理投资建议、季度或预测')
    if any(n in q and n not in names for n in companies) or any(int(a)!=y for a in re.findall(r'20\d\d',q)):
        raise ValueError('问题与所选公司或报告年度不一致')
    if focus in ('agent','auto','team') and not re.search('对比|比较|营收|营业收入|成本|归母|毛利|风险|经营|增收|利润',q):
        raise ValueError('请明确要比较的内容，例如“哪家毛利率更高？”')
    return dict(companies=names,year=y,as_of=day,focus=focus,question=q.strip())


def choose(request):
    if request['focus']!='auto':
        return request['focus'],'指定任务'
    q = request['question']
    method = '本地规则'
    # The model can only select a predefined tool bundle. No SQL, figures or documents leave the worker.
    if all(os.getenv(k) for k in ('FIN_MODEL','FIN_API_KEY','FIN_BASE_URL')):
        try:
            from openai import OpenAI
            with OpenAI(api_key=os.environ['FIN_API_KEY'],base_url=os.environ['FIN_BASE_URL'],
                        timeout=8,max_retries=0) as client:
                res = client.chat.completions.create(model=os.environ['FIN_MODEL'],messages=[
                    {'role':'system','content':'只选择一个工具方案，纯毛利率对比输出 margin，纯风险摘录输出 risk，其他财报比较或综合任务输出 full。只返回英文标签。'},
                    {'role':'user','content':q}])
                label = res.choices[0].message.content.strip()
                if label in FOCUS:
                    return label,'模型规划（限定工具）'
        except Exception:
            pass
        method = '模型不可用或输出不合法，回退本地规则'
    return rule_mode(q),method


def rule_mode(q):
    numbers = re.search('营收|收入|归母|成本|利润|增收|盈利|经营',q)
    if '风险' in q and not numbers and '毛利' not in q:
        return 'risk'
    if '毛利率' in q and not numbers and not re.search('风险|为什么|为何|原因|归因',q):
        return 'margin'
    return 'full'


class State(TypedDict, total=False):
    request: dict
    snapshot: list
    revision: str
    mode: str
    trace: list
    items: list
    result: dict
    runtime: str
    visible: dict
    discussion: bool
    screening: bool
    risks: bool
    external: bool
    local_only: bool
    targets: list
    missing: list
    first_topic: str
    completed: list
    model_calls: int
    messages: list
    decision: dict
    events: list
    fallback: str


def plan(state):
    req=state['request']
    q=req['question']
    iterative=req['focus']=='agent'
    external=iterative and not state.get('local_only') and planner.configured()
    if iterative:
        mode=rule_mode(q)
        method='多轮工具规划' if external else '本地工具规划'
    else:
        mode=rule_mode(q) if req['focus']=='auto' else req['focus']
        method='指定任务'
    screen=iterative and mode=='full' and bool(re.search(
        '增收不增利|增收但.*(?:利润|归母).*(?:降|减少|下滑)|(?:营收|营业收入).*(?:增|涨|上升).*利润.*(?:降|减少|下滑)',q))
    trace=[f'{method}：{FOCUS[mode]}','锁定批次 '+state['revision'][:10]+'，按年度、披露日和合并口径筛选']
    if screen:
        trace.append('筛选口径：营业收入增长且归母净利润下降；仅为匹配公司补查经营解释')
    visible={}
    items=[]
    for idx,name in enumerate(req['companies'],1):
        tag=f'C{idx}'
        item=dict(company=name,tag=tag,status='ok',evidence=[],metrics={},notes=[],gaps=[])
        items.append(item)
        candidates=sorted(((i,r) for i,r in enumerate(state['snapshot']) if r['company']==name
                          and r['year']==req['year'] and r['scope']=='合并' and r['disclosed']<=req['as_of']),
                          key=lambda pair:pair[1]['disclosed'],reverse=True)
        if not candidates or (len(candidates)>1 and candidates[0][1]['disclosed']==candidates[1][1]['disclosed']):
            item['status']='unavailable'
            item['gaps'].append('同日多版本冲突，未采用' if candidates else '截止日没有可用的该年度年报')
            trace.append(f'{name}：'+item['gaps'][0])
            continue
        rid,source=candidates[0]
        visible[tag]=rid
        item.update({k:source[k] for k in ('disclosed','version','sheet')})
        trace.append(f"{name}：选定 {source['version']}（{source['disclosed']}）")
    if not iterative and visible:
        mode,method=choose(req)
        trace[0]=f'{method}：{FOCUS[mode]}'
    if not visible:
        trace[0]='没有可用报告，跳过模型和工具调用'
    return dict(mode=mode,trace=trace,visible=visible,items=items,screening=screen,
                risks=mode=='risk' or (mode=='full' and (not iterative or '风险' in q or '综合' in q)),
                discussion=mode=='full',targets=[],missing=[],first_topic='',completed=[],events=[],
                external=external,model_calls=0,fallback='',messages=[])


def measures(db,rid,source,item,mode):
    unit=source['unit']
    tag=item['tag']
    amounts=agent.facts(db,rid,unit)
    for j,k in enumerate(KEYS if mode=='full' else KEYS[:2]):
        if k not in amounts:
            item['gaps'].append('缺少'+k)
            continue
        a,b=amounts[k]
        ref=f'{tag}-F{j+1}'
        pair=source['rows'][k]
        if tuple(Decimal(v)*UNITS[unit] for v in pair)!=(a,b):
            raise ValueError('归一金额与原始单元格不符')
        quote=f"上年 {pair[0]} {unit}；本期 {pair[1]} {unit}"
        item['evidence'].append(dict(id=ref,page=source['page'],section=k,cell=f'B{9+j}:C{9+j}',text=quote))
        item['metrics'][k]=metric(a,b,[ref])
    if not all(k in amounts for k in KEYS[:2]):
        return False
    rev,cost=(amounts[k] for k in KEYS[:2])
    gross=[r-c for r,c in zip(rev,cost)]
    ratios=[g*100/r if r>0 else None for g,r in zip(gross,rev)]
    refs=[tag+'-F1',tag+'-F2']
    item['metrics']['毛利']=metric(*gross,refs)
    item['metrics']['毛利率']=metric(*ratios,refs,ratio=True)
    if None in ratios:
        item['gaps'].append('收入非正，对应期间毛利率不可比')
    match=False
    if mode=='full' and KEYS[2] in amounts:
        p0,p1=amounts[KEYS[2]]
        match=rev[1]>rev[0] and p1<p0
        item['income_up_profit_down']=match
        if match:
            item['notes'].append(f'增收但归母净利润下降 [{tag}-F1, {tag}-F3]')
        item['notes'].append(f'毛利变动 {agent.fmt(gross[1]-gross[0])} 亿元 [{tag}-F1, {tag}-F2]')
    return match


def execute(state):
    # Model input never controls report IDs, entity names, dates, source sections or SQL.
    d=state['decision']
    name=d['tool']
    allowed=planner.options(state)
    topic=d['args'].get('topic')
    if name not in allowed or (allowed[name] and topic not in allowed[name]):
        raise ValueError('非法状态转换')
    started=time.monotonic()
    items=deepcopy(state['items'])
    trace=list(state['trace'])
    targets=list(state['targets'])
    missing=list(state['missing'])
    scope=list(state['visible'])
    primary=state['first_topic']
    if name=='find_discussion':
        scope=targets.copy()
        primary=topic
    elif name=='follow_up':
        scope=missing.copy()
        missing=[]
    count=0
    unresolved=[]
    searches=[]
    # Rebuild a read-only index over only the eligible subset; keep original positions out of SQL.
    records=[state['snapshot'][state['visible'][tag]] for tag in scope]
    by_tag={i['tag']:i for i in items}
    with closing(load_db(records)) as db:
        for rid,tag in enumerate(scope):
            item=by_tag[tag]
            source=records[rid]
            company=item['company']
            if name=='compare_metrics':
                match=measures(db,rid,source,item,state['mode'])
                count+=len(item['metrics'])
                if state['discussion'] and (not state['screening'] or match):
                    targets.append(tag)
                trace.append(f'{company}：SQL 取数，按人民币亿元统一单位并用 Decimal 计算')
            elif name=='search_risks':
                query=state['request']['question']
                if state['mode']=='full' and '风险' in query:
                    before,_,suffix=query.partition('风险')
                    query=re.split(r'[，,；;。]|以及|并分析|并比较|和|与',before)[-1]+'风险'
                    if re.match(r'^\s*[：:]',suffix):
                        query+=re.split(r'[，,；;。？?]',suffix)[0]
                terms,generic=retrieval.risk_query(query,state['request']['companies'])
                lines,info=retrieval.retrieve(db,rid,source,'风险因素',terms,
                                               include_all=generic,revision=state['revision'])
                searches.append(dict(info,company=tag))
                trace.append(f'{company}：风险段落检索 {len(lines)} 条')
                add_quotes(item,source,lines,'R','风险因素')
                count+=len(lines)
                if not lines:
                    unresolved.append(tag)
            else:
                label,terms=planner.TOPICS[topic]
                lines,info=retrieval.retrieve(db,rid,source,'经营讨论',terms,revision=state['revision'])
                searches.append(dict(info,company=tag))
                step='经营讨论初检' if name=='find_discussion' else '补查一次'
                trace.append(f'{company}：{step}（{label}），命中 {len(lines)} 条')
                if not lines:
                    missing.append(tag)
                    unresolved.append(tag)
                if lines or name=='follow_up':
                    add_quotes(item,source,lines,'T','经营讨论')
                count+=len(lines)
            if item['gaps']:
                item['status']='partial'
    observation={'processed':len(scope),'found':count,'no_hits':len(unresolved)}
    if name=='compare_metrics':
        observation['discussion_targets']=len(targets)
    event=dict(step=len(state['events'])+1,tool=name,label=planner.LABELS[name],source=d['origin'],
               companies=scope,topic=topic,topic_label=planner.TOPICS[topic][0] if topic else '',
               hits=count,unit='个指标' if name=='compare_metrics' else '条原文',unresolved=unresolved,
               ms=d['plan_ms']+round((time.monotonic()-started)*1000))
    if searches:
        event['searches']=searches
    if state['fallback'] and not any('接管' in s for s in trace):
        trace.append(state['fallback'])
    return dict(items=items,trace=trace,targets=targets,missing=missing,first_topic=primary,
                completed=state['completed']+[name],events=state['events']+[event],
                messages=state['messages']+planner.feedback(d,observation))


def next_step(state):
    if state['visible'] and planner.options(state):
        return 'decide'
    return 'publish'


def metric(a,b,refs,ratio=False):
    def display(v):
        return '不可比' if v is None else agent.fmt(v)+('%' if ratio else ' 亿元')
    return dict(previous=display(a),current=display(b),change=agent.change(a,b,ratio),
                value=str(b) if b is not None else None,refs=refs)


def add_quotes(item,source,hits,kind,section):
    if not hits:
        item['gaps'].append(f'{section}未找到相关原文，不推断原因' if kind=='T' else '未找到匹配的风险摘录，不代表没有风险')
    for i,hit in enumerate(hits,1):
        pos=hit['parent']
        match=hit['match']
        if (not 0<=pos<len(source['text']) or source['text'][pos]!=[hit['page'],section,hit['text']]
                or source['refs'][pos]!=hit['cell'] or hit['section']!=section
                or not 0<=match['start']<match['end']<=len(hit['text'])
                or hit['text'][match['start']:match['end']]!=match['excerpt']):
            raise ValueError('检索内容与原文不一致')
        doc=source.get('pdf',{}).get(hit['cell'])
        item['evidence'].append(dict(id=f"{item['tag']}-{kind}{i}",cell=hit['cell'],section=section,source=doc,
                                      page=hit['page'],text=hit['text'],match=match))


def publish(state):
    items,req=state['items'],state['request']
    if next_step(state)!='publish':
        raise ValueError('尚有必需工具没有完成')
    all_ids=set()
    for item in items:
        local={e['id'] for e in item['evidence']}
        if len(local)!=len(item['evidence']) or local & all_ids:
            raise ValueError('重复引用')
        all_ids.update(local)
        if any(not set(m['refs'])<=local for m in item['metrics'].values()):
            raise ValueError('指标引用不完整')
        if any(ref not in local for note in item['notes'] for ref in re.findall(r'C\d+-F\d+',note)):
            raise ValueError('结论引用不完整')
    valid=[i for i in items if i['metrics'].get('毛利率',{}).get('value') is not None]
    if state['mode']=='risk':
        matched=[i for i in items if i['evidence']]
        summary=('找到相关风险披露：'+'、'.join(i['company'] for i in matched)+'。不根据披露段落数量评定风险高低。'
                 if matched else '所选公司中没有找到可引用的对应风险段落。这不代表风险不存在。')
    elif len(items)==1:
        item=items[0]
        margin=item['metrics'].get('毛利率')
        summary=(f"{item['company']}：本期毛利率 {margin['current']}，变动 {margin['change']} [{', '.join(margin['refs'])}]"
                 if valid else '该企业本期没有可比的毛利率数据。')
    elif len(valid)!=len(items):
        summary='部分公司无可比数据，不对全组排名。'
    else:
        def margin(i):
            return Decimal(i['metrics']['毛利率']['value'])
        lo,hi=min(map(margin,valid)),max(map(margin,valid))
        leaders=[i for i in valid if margin(i)==hi]
        winners='、'.join(i['company'] for i in leaders)
        summary=(f'本期毛利率相同，均为 {agent.fmt(hi)}%。' if lo==hi else
                 f'本期毛利率最高：{winners}（{agent.fmt(hi)}%），组内最高与最低相差 {agent.fmt(hi-lo)} 个百分点。')
        summary+=' ['+', '.join(ref for i in valid for ref in i['metrics']['毛利率']['refs'])+']'
    if state['mode']=='full':
        margin_summary=summary
        if state['screening']:
            summary=''
        affected=[i for i in items if i.get('income_up_profit_down')]
        if affected:
            summary+=' 增收但归母净利润下降：'+'、'.join(i['company'] for i in affected)+'。 ['+', '.join(i['tag']+f'-F{j}' for i in affected for j in (1,3))+']'
        elif state['screening']:
            checked=[i for i in items if 'income_up_profit_down' in i]
            if checked:
                refs=', '.join(i['tag']+f'-F{j}' for i in checked for j in (1,3))
                summary+=f' 已披露且可核算的公司中，没有同时出现营收增长、归母净利润下降的企业。 [{refs}]'
            else:
                summary+=' 没有可用于增收不增利筛选的完整数据。'
        if state['screening']:
            for i in affected:
                refs=[e['id'] for e in i['evidence'] if e['section']=='经营讨论']
                if refs:
                    summary+=f" {i['company']}：找到相关经营讨论 [{', '.join(refs)}]，详见原文。"
                else:
                    summary+=f" {i['company']}：未找到可引用的经营解释。"
            if any(i['status']=='unavailable' for i in items) or '毛利率' in req['question']:
                summary+=' '+margin_summary
            summary=summary.strip()
    status='partial' if any(i['gaps'] for i in items) else 'complete'
    trace=state['trace']+[f'核对原文位置与指标引用，共 {len(all_ids)} 条依据','生成报告快照']
    if state['fallback']:
        strategy='fallback'
    elif state['model_calls']:
        strategy='function_calling'
    elif not state['visible']:
        strategy='no_data'
    elif req['focus']=='auto' and trace[0].startswith('模型规划'):
        strategy='classifier'
    else:
        strategy='local'
    searches=[s for event in state['events'] for s in event.get('searches',[])]
    audit=dict(retrieval=sorted({s['backend'] for s in searches}),
               notices=list(dict.fromkeys(n for s in searches for n in s['fallback'])),
               strategy=strategy,model_calls=state['model_calls'],fallback=state['fallback'],
               max_rounds=planner.MAX_ROUNDS,steps=state['events'])
    return {'result':dict(summary=summary,execution=audit,items=items,trace=trace,revision=state['revision'],request=req,
                 status=status,mode=state['mode'],runtime=state['runtime'],version=VERSION,
                 warning='模拟年报，仅供演示。经营讨论是相关原文，不证明单一因素导致全部利润变化。')}


@lru_cache(maxsize=1)
def graph():
    from langgraph.graph import StateGraph, START, END
    flow=StateGraph(State)
    flow.add_node('plan',plan)
    flow.add_node('decide',planner.decide)
    flow.add_node('execute',execute)
    flow.add_node('publish',publish)
    flow.add_edge(START,'plan')
    for node in ('plan','execute'):
        flow.add_conditional_edges(node,next_step,{'decide':'decide','publish':'publish'})
    flow.add_edge('decide','execute')
    flow.add_edge('publish',END)
    return flow.compile()


def run(request,snapshot,revision,runtime='python',*,followup=False):
    request=validate(request,{r['company'] for r in snapshot},followup=followup)
    state=State(request=request,snapshot=snapshot,revision=revision,runtime=runtime,local_only=followup)
    with localcontext() as ctx:
        ctx.prec=64
        if request['focus']=='team':
            from research import team
            return team.run(state)
        if runtime=='langgraph':
            return graph().invoke(state,config={'recursion_limit':16})['result']
        if runtime!='python':
            raise ValueError('未知编排方式')
        state.update(plan(state))
        while next_step(state)=='decide':
            state.update(planner.decide(state))
            state.update(execute(state))
        return publish(state)['result']


def render(report):
    r=report['request']
    title=('协作投研 · ' if 'collaboration' in report else '')+FOCUS[report['mode']]
    lines=['FinSight | '+title,f"{r['year']} 年报，信息截止 {r['as_of']}",
           '批次 '+report['revision'], report['warning'],r['question'],report['summary']]
    if 'context' in report:
        frame=report['context']
        lines[4:5]=[f"追问第 {frame['turn']} 轮：{frame['original']}",'研究主题：'+r['question'],
                    frame['reason']+'：'+'、'.join(r['companies']),'上轮报告：'+frame['parent'],
                    '沿用原始批次与截止日，本轮重新取证。']
    for i in report['items']:
        lines.extend(['',i['company']+'  '+i.get('version','')+'  '+i.get('disclosed','')])
        for k,m in i['metrics'].items():
            lines.append(f"{k}：{m['previous']} → {m['current']}；变化 {m['change']} [{', '.join(m['refs'])}]")
        lines.extend(i['notes'])
        lines.extend('缺口：'+g for g in i['gaps'])
        for e in i['evidence']:
            location=e['cell'] if e.get('source') else f"{i['sheet']}!{e['cell']} · 模拟第 {e['page']} 页"
            lines.append(f"[{e['id']}] {location} · {e['section']}：{e['text']}")
            if 'match' in e:
                match=e['match']
                lines.append(f"   片段 {match['start']+1}–{match['end']} 字 · 排名 {match['ranks']} · RRF {match['rrf']:.6f}")
    if 'collaboration' in report:
        c=report['collaboration']
        companies={i['tag']:i['company'] for i in report['items']}
        lines.extend(['',f"协作投研 / 分工与复核 / {c['review_rounds']} 轮复核，{c['checks']} 项指标，保留 {c['citations']} 条依据"])
        for row in c['timeline']:
            phase=row['phase']
            parallel=' 并行' if phase in c['parallel_phases'] else ''
            scope='、'.join(companies[t] for t in row['companies']) or '无可用报告'
            lines.append(f"阶段 {phase+1}{parallel}｜{row['label']}｜{scope}｜{row['detail']}")
            if row.get('retry_targets'):
                lines.append('   待补查：'+'、'.join(companies[t] for t in row['retry_targets']))
        for x in c['conflicts']:
            lines.append(f"隔离记录：{companies[x['tag']]} 第 {x['page']} 页 {x['cell']}：{x['reason']}")
    if 'execution' in report:
        audit=report['execution']
        lines.extend(['',f"工具记录 / {audit['strategy']} / 多轮规划请求 {audit['model_calls']} 次"])
        lines.extend(audit.get('notices',[]))
        companies={i['tag']:i['company'] for i in report['items']}
        for e in audit['steps']:
            lines.append(f"{e['step']}. {e['label']} {e['topic_label']}（{e['source']}）｜{'、'.join(companies[t] for t in e['companies'])}｜{e['hits']} {e['unit']}｜{e['ms']} ms")
            for search in e.get('searches',[]):
                lines.append(f"   {companies[search['company']]}：{search['backend']}，{search['rerank']}，{search['chunks']} 个子块，返回 {search['returned']} 段。")
            if e['unresolved']:
                lines.append('   未命中：'+'、'.join(companies[t] for t in e['unresolved']))
    lines.extend(['','执行记录 / '+report['version']+' / '+report['runtime'],*report['trace']])
    return '\n'.join(lines)+'\n'
