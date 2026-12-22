"""Dependency-aware specialist orchestration. Shared core for local and LangGraph execution."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from decimal import localcontext
from functools import lru_cache
import re
import time

from research import engine,planner,review

ROLES={'supervisor':'任务调度','finance':'财务核算','research':'经营研究','risk':'风险检索',
       'critic':'独立复核','report':'报告汇总'}
TOOLS={'finance':'compare_metrics','risk':'search_risks','research':'find_discussion'}


class TeamState(engine.State,total=False):
    timeline:list
    issues:list
    failures:list
    risk_targets:list
    dependent:bool
    remaining:bool
    pending:list
    round:int
    phase:int
    checked:int
    citations:int


def record(role,phase,tags,detail,*,status='ok',ms=0,after=()):
    return dict(role=role,label=ROLES[role],phase=phase,companies=list(tags),detail=detail,
                status=status,ms=ms,after=list(after))


def supervisor(state):
    request=state['request']
    plan=engine.plan(dict(state,request=dict(request,focus='agent')))
    q=request['question']
    # A screen always precedes the targeted risk search, except for explicit group-wide risk queries.
    group_risk=re.search(r'(?:所有|全部|各家|全组|每家)(?:企业|公司)?[^，。；,;？?]{0,12}风险',q)
    remaining=bool(plan['screening'] and plan['risks'] and re.search(
        r'(?:其余|剩余|其他|未命中|未入选|不符合条件)的?(?:公司|企业|各家|几家|两家|一家)[^，。；,;？?]{0,12}风险',q))
    dependent=plan['screening'] and plan['risks'] and (remaining or not group_risk)
    visible=list(plan['visible'])
    roles=[]
    if visible:
        if plan['mode']!='risk':
            roles.append('finance')
        if plan['risks'] and not dependent:
            roles.append('risk')
    detail=('先筛选企业，经营查匹配公司，风险查明确不匹配的公司' if remaining else
            '先筛选企业，经营与风险分支仅查匹配公司' if dependent else
            '财务核算和全组风险检索互不依赖' if len(roles)==2 else
            '只执行问题所需的专业任务') if visible else '截止日无可用报告，不派发分析'
    plan['trace'][0]='协作调度：'+detail
    return dict(plan,pending=roles,risk_targets=visible if 'risk' in roles else [],dependent=dependent,remaining=remaining,
                phase=0,round=0,failures=[],issues=[],timeline=[record('supervisor',0,visible,detail)])


def specialist(state,role):
    """Each role receives a private state and only its assigned tool. Never merge by completion order."""
    name='follow_up' if role=='research' and state['round'] else TOOLS[role]
    scope={'finance':list(state['visible']),'risk':state['risk_targets'],
           'research':state['missing'] if state['round'] else state['targets']}[role]
    started=time.monotonic()
    selected=[deepcopy(state['snapshot'][state['visible'][tag]]) for tag in scope]
    local=dict(state,visible={tag:index for index,tag in enumerate(scope)},snapshot=selected,
               items=deepcopy([i for i in state['items'] if i['tag'] in scope]),
               trace=[],events=[],messages=state['messages'][:])
    if role=='risk' and state['screening']:
        q=state['request']['question']
        part=re.split(r'[，,；;。？?]|以及|并分析|并比较|和|与',q.split('风险',1)[0])[-1]
        part=re.sub(r'^.*?增收不增利|其余|剩余|其他|未命中|未入选|不符合条件|它们|这些|这几家|这两家|他们|其中|相关公司|这类企业|上述企业|'
                    r'分别|有哪些|有什么|面临|存在|请说明|还需关注|同时|全组|列出|说明|关注|披露|的|及其|^其','',part)
        suffix=q.partition('风险')[2]
        local['request']=dict(state['request'],question=part+'风险'+suffix)
    # Research can ask the configured model to choose a whitelisted topic. Accounting,
    # risk filters, authorizations, review and publication never depend on model text.
    if role=='research':
        local['risks']=False
        local.update(planner.decide(local))
    else:
        local['decision']=dict(tool=name,args={},origin='local',ident=None,plan_ms=0)
    review.require(local['decision']['tool']==name,'专业节点超出指定职责')
    try:
        with localcontext() as ctx:
            ctx.prec=64
            result=engine.execute(local)
    except (TimeoutError,ConnectionError):
        if role=='finance':
            raise
        result=None
    elapsed=round((time.monotonic()-started)*1000)
    return dict(role=role,tool=name,scope=scope,result=result,ms=elapsed,
                model_calls=local['model_calls'],fallback=local['fallback'])


def merge(state,outputs):
    items=deepcopy(state['items'])
    merged={i['tag']:i for i in items}
    timeline=list(state['timeline']);events=list(state['events']);trace=list(state['trace'])
    failures=list(state['failures']);completed=list(state['completed'])
    phase=state['phase']+1
    update={}
    for out in outputs:
        role=out['role'];result=out['result'];scope=out['scope']
        after=['critic'] if state['round'] else (['finance'] if role=='research' or (role=='risk' and state['dependent']) else ['supervisor'])
        completed.append(out['tool'])
        if role=='research':
            update.update(model_calls=out['model_calls'],fallback=out['fallback'])
        if result is None:
            failures.append(role)
            gap=('经营讨论' if role=='research' else '风险因素')+'检索服务不可用，未得出相关结论'
            for tag in scope:
                merged[tag]['gaps'].append(gap)
            timeline.append(record(role,phase,scope,gap,status='unavailable',ms=out['ms'],after=after))
            trace.append(gap)
            continue
        event=dict(result['events'][0],step=len(events)+1,role=role,phase=phase)
        review.require(event['tool']==out['tool'] and event['companies']==scope,'分支返回范围不符')
        events.append(event);trace.extend(result['trace'])
        review.require([i['tag'] for i in result['items']]==scope,'专业分支缺少企业结果')
        for child in result['items']:
            tag=child['tag']
            review.require(tag in scope and child['company']==merged[tag]['company'],'分支返回了其他企业')
            target=merged[tag]
            prior=next(i for i in state['items'] if i['tag']==tag)['evidence']
            prefix={'finance':'F','risk':'R','research':'T'}[role]
            additions=child['evidence'][len(prior):]
            review.require(child['evidence'][:len(prior)]==prior and
                           all(e['id'].startswith(tag+'-'+prefix) for e in additions),
                           '分支修改原有证据或越权添加引用')
            target['evidence'].extend(additions)
            if role=='finance':
                target['metrics']=child['metrics'];target['notes']=child['notes']
                if 'income_up_profit_down' in child:
                    target['income_up_profit_down']=child['income_up_profit_down']
            for gap in child['gaps']:
                if gap not in target['gaps']:
                    target['gaps'].append(gap)
        if role=='finance':
            expected=[i['tag'] for i in result['items'] if state['discussion'] and
                      (not state['screening'] or i.get('income_up_profit_down'))]
            review.require(result['targets']==expected,'财务分支返回了不符的筛选范围')
            update['targets']=expected
        if role=='research':
            update.update(messages=result['messages'],first_topic=result['first_topic'])
        detail=f"{event['label']}：{event['hits']} {event['unit']}"
        if role=='finance' and state['screening']:
            detail+=f"，筛出 {len(result['targets'])} 家"
        timeline.append(record(role,phase,scope,detail,status='gap' if event['unresolved'] else 'ok',
                               ms=out['ms'],after=after))
    return dict(update,items=items,timeline=timeline,events=events,trace=trace,failures=failures,
                completed=completed,phase=phase)


def dispatch(state):
    roles=state['pending']
    if len(roles)>1:
        with ThreadPoolExecutor(max_workers=2,thread_name_prefix='fin-research') as pool:
            futures=[pool.submit(specialist,state,role) for role in roles]
            outputs=[f.result() for f in futures]
    else:
        outputs=[specialist(state,role) for role in roles]
    result=merge(state,outputs)
    pending=[]
    if 'finance' in roles:
        if result['targets']:
            pending.append('research')
        if state['dependent']:
            # Missing reports and incomplete calculations never count as a negative screen.
            risk_targets=([i['tag'] for i in result['items'] if i.get('income_up_profit_down') is False]
                          if state['remaining'] else result['targets'][:])
            result['risk_targets']=risk_targets
            if risk_targets:
                pending.append('risk')
            else:
                result['risks']=False
                result['trace'].append('没有可确认属于指定风险范围的企业，不检索关联风险')
    result['pending']=pending
    return result


def critic(state):
    checked=review.inspect(state)
    phase=state['phase']+1
    missing=checked['missing']
    detail=f"复算 {checked['checked']} 项指标，回查 {checked['citations']} 条依据"
    if checked['issues']:
        detail+=f"，隔离 {len(checked['issues'])} 处方向冲突"
    if missing:
        detail+=f'；仅对 {len(missing)} 家缺证企业补查一次'
    elif state['round']:
        detail+='；补查结束，不再重试'
    status='retry' if missing else ('gap' if any(i['gaps'] for i in checked['items']) else 'ok')
    after=['research'] if state['round'] else list(dict.fromkeys(
        e['role'] for e in state['timeline'] if e['role'] in TOOLS)) or ['supervisor']
    entry=record('critic',phase,list(state['visible']),detail,status=status,after=after)
    entry['retry_targets']=missing.copy()
    return dict(checked,phase=phase,timeline=state['timeline']+[entry],trace=state['trace']+[detail],
                pending=['research'] if missing else [],round=1 if missing else state['round'])


def report(state):
    review.require(not state['pending'] and not state['missing'],'复核尚未收敛')
    result=engine.publish(state)['result']
    result['version']='research-v4.0'
    disposition=('无可用报告，仅列出数据缺口' if not state['visible'] else
                 '发布已核对部分，保留缺口' if result['status']=='partial' else '发布已核对报告')
    info=state['timeline']+[record('report',state['phase']+1,list(state['visible']),disposition,after=['critic'])]
    result['collaboration']=dict(timeline=info,review_rounds=1+state['round'],
        retries=state['round'],conflicts=state['issues'],failures=state['failures'],
        checks=state['checked'],citations=state['citations'],risk_scope=state['risk_targets'],
        research_scope=state['targets'],parallel_phases=sorted({e['phase'] for e in info
            if sum(t['phase']==e['phase'] for t in info)>1}))
    result['execution']['max_model_calls']=2
    if not state['visible']:
        result['summary']='截止日没有可供比较的合并年报，请核对报告年度、日期与版本。'
    if state['visible'] and state['remaining'] and not state['risk_targets']:
        result['summary']+=' 没有可确认为筛选范围之外的企业，未检索其余企业风险。'
    if state['issues']:
        result['summary']+=' 部分经营表述与报表方向不一致，已排除冲突段落，详见复核记录。'
    if state['visible'] and state['risks'] and state['mode']!='risk':
        evidence=[(i['company'],e['id']) for i in state['items'] for e in i['evidence'] if e['section']=='风险因素']
        if evidence:
            result['summary']+=' 找到风险披露：'+'、'.join(dict.fromkeys(n for n,_ in evidence))+'。 ['+', '.join(k for _,k in evidence)+']'
        else:
            result['summary']+=' 当前范围没有可引用的风险段落，不代表不存在风险。'
    return {'result':result}


def route(state):
    return 'dispatch' if state['pending'] else 'critic'


def after_review(state):
    return 'dispatch' if state['pending'] else 'report'


@lru_cache(maxsize=1)
def graph():
    from langgraph.graph import StateGraph,START,END
    g=StateGraph(TeamState)
    for name,fn in [('supervisor',supervisor),('dispatch',dispatch),('critic',critic),('report',report)]:
        g.add_node(name,fn)
    g.add_edge(START,'supervisor')
    for node in ('supervisor','dispatch'):
        g.add_conditional_edges(node,route,{'dispatch':'dispatch','critic':'critic'})
    g.add_conditional_edges('critic',after_review,{'dispatch':'dispatch','report':'report'})
    g.add_edge('report',END)
    return g.compile()


def run(state):
    if state['runtime']=='langgraph':
        return graph().invoke(state,config={'recursion_limit':12})['result']
    if state['runtime']!='python':
        raise ValueError('未知编排方式')
    state=dict(state,**supervisor(state))
    for _ in range(7):
        if state['pending']:
            state.update(dispatch(state))
        else:
            state.update(critic(state))
            if not state['pending']:
                return report(state)['result']
    raise RuntimeError('协作执行超出上限')
