"""Independent checks against the pinned source, not a second model voting on the answer."""
from copy import deepcopy
from decimal import Decimal
import re

import agent
from ingest import KEYS, UNITS

# Only flag explicit changes for the same metric. Avoid interpreting costs per unit,
# segment-level claims, forecasts, or changes in growth rate as group-level results.
_DIRECTION = re.compile(
    r'(营业收入|营收|营业成本|归母净利润|毛利率)(?:较上年同期|较上年|较去年|同比|本期|比上年|总额|整体|\s)*'
    r'(下降|减少|下滑|降低|上升|增加|增长|提高|持平)')
_PROTECTED = re.compile(r'预计|可能|或将|若|假如|计划|上季度|未来|明年|去年同期曾|分部|子公司|板块|单季|业务线')


def require(condition,reason):
    if not condition:
        raise ValueError('复核失败：'+reason)


def original_pairs(source,mode):
    values={}
    for key in (KEYS[:2] if mode=='margin' else KEYS):
        if key in source['rows']:
            values[key]=tuple(Decimal(v)*UNITS[source['unit']] for v in source['rows'][key])
    if KEYS[0] in values and KEYS[1] in values:
        revenue,cost=values[KEYS[0]],values[KEYS[1]]
        values['毛利']=tuple(revenue[i]-cost[i] for i in (0,1))
        values['毛利率']=tuple(None if revenue[i]<=0 else values['毛利'][i]*100/revenue[i] for i in (0,1))
    return values


def expected_change(a,b,ratio):
    if a is None or b is None:
        return '无法计算'
    delta=b-a
    if ratio:
        return agent.fmt(delta)+' 个百分点'
    if a<=0:
        return '基数非正，仅列差额 '+agent.fmt(delta)+' 亿元'
    return agent.fmt(delta*100/a)+'%'


def check_numbers(item,source,mode):
    pairs=original_pairs(source,mode) if mode!='risk' else {}
    metrics=item['metrics']
    require(set(pairs)==set(metrics),'指标缺失或范围不符')
    tag=item['tag']
    expected=[]
    for key,(a,b) in pairs.items():
        ref=[tag+'-F'+str(KEYS.index(key)+1)] if key in KEYS else [tag+'-F1',tag+'-F2']
        ratio=key=='毛利率'
        def display(value):
            return '不可比' if value is None else agent.fmt(value)+('%' if ratio else ' 亿元')
        expected_row=dict(previous=display(a),current=display(b),change=expected_change(a,b,ratio),
                          value=str(b) if b is not None else None,refs=ref)
        require(metrics[key]==expected_row,'金额、同比或公式不一致')
        if key in KEYS:
            idx=KEYS.index(key)+9
            prev,now=source['rows'][key]
            unit=source['unit']
            expected.append(dict(id=ref[0],page=source['page'],section=key,cell=f'B{idx}:C{idx}',
                                 text=f'上年 {prev} {unit}；本期 {now} {unit}'))
    require([e for e in item['evidence'] if '-F' in e['id']]==expected,'原始金额与表格位置不符')
    notes=[]
    if all(k in pairs for k in KEYS):
        r0,r1=pairs[KEYS[0]];p0,p1=pairs[KEYS[2]]
        match=r1>r0 and p1<p0
        require(item.get('income_up_profit_down') is match,'筛选标记错误')
        if match:
            notes.append(f'增收但归母净利润下降 [{tag}-F1, {tag}-F3]')
        g0,g1=pairs['毛利']
        notes.append(f'毛利变动 {agent.fmt(g1-g0)} 亿元 [{tag}-F1, {tag}-F2]')
    else:
        require('income_up_profit_down' not in item,'缺少筛选依据')
    require(item['notes']==notes,'存在未获数字支持的说明')
    return pairs


def conflict(text,pairs):
    for clause in re.split(r'[。；！？\n]|[，,](?=但|而|不过|本期|本年|公司本期)',text):
        for m in _DIRECTION.finditer(clause):
            prefix=clause[:m.start()]
            if _PROTECTED.search(prefix) or re.search(r'单位|单件|每吨|每台|当季|季度|去年|上年|其他公司|分产品|同比增速',prefix):
                continue
            if re.match('幅度|速度|趋势|率|空间',clause[m.end():]):
                continue
            name,direction=m.groups()
            key=KEYS[0] if name=='营收' else name
            if key not in pairs or None in pairs[key]:
                continue
            a,b=pairs[key]
            actual=(b>a)-(b<a)
            stated=0 if direction=='持平' else (1 if direction in ('增加','增长','提高','上升') else -1)
            if actual!=stated:
                return key
    return None


def check_source(item,source):
    for e in item['evidence']:
        if '-F' in e['id']:
            continue
        kind={'经营讨论':'T','风险因素':'R'}.get(e['section'])
        require(kind and re.fullmatch(item['tag']+'-'+kind+r'[1-9]\d*',e['id']),'跨企业或跨章节引用')
        require(any(ref==e['cell'] and line==[e['page'],e['section'],e['text']]
                    for ref,line in zip(source['refs'],source['text'])),'证据与当前版本不符')
        require(e.get('source')==source.get('pdf',{}).get(e['cell']),'补充材料定位错误')
        match=e['match'];a,b=match['start'],match['end']
        require(0<=a<b<=len(e['text']) and e['text'][a:b]==match['excerpt'],'证据偏移不符')


def inspect(state):
    """Return vetted items and requests for at most one more search; never change facts."""
    items=deepcopy(state['items'])
    req=state['request']
    issues=list(state['issues'])
    retry=[];checked=0;citations=0
    require(len(items)==len(req['companies']),'企业数量不符')
    for n,item in enumerate(items,1):
        tag=f'C{n}'
        require(item['tag']==tag and item['company']==req['companies'][n-1],'公司顺序错误')
        if tag not in state['visible']:
            require(not (item['evidence'] or item['notes'] or item['metrics']),'不可见报告泄露')
            continue
        source=state['snapshot'][state['visible'][tag]]
        require(source['company']==item['company'] and source['year']==req['year'] and
                source['scope']=='合并' and source['disclosed']<=req['as_of'] and
                all(source[k]==item[k] for k in ('sheet','version','disclosed')),'报告口径不符')
        pairs=check_numbers(item,source,state['mode'])
        checked+=len(pairs)
        check_source(item,source)
        keep=[]
        for e in item['evidence']:
            section=e['section']
            if section=='风险因素':
                require(tag in state['risk_targets'],'风险引用超出范围')
            if section=='经营讨论':
                require(tag in state['targets'],'经营引用超出范围')
                key=conflict(e['text'],pairs)
                if key:
                    issue=dict(tag=tag,metric=key,cell=e['cell'],page=e['page'],
                               reason=f'{key}文字变动方向与合并报表不一致，已隔离该段，需复核口径')
                    if issue not in issues:
                        issues.append(issue)
                    if issue['reason'] not in item['gaps']:
                        item['gaps'].append(issue['reason'])
                    continue
            keep.append(e)
        item['evidence']=keep
        citations+=len(keep)
        if tag in state['targets'] and not any(e['section']=='经营讨论' for e in keep):
            if not state['round'] and 'research' not in state['failures']:
                retry.append(tag)
            elif not any('经营讨论' in gap for gap in item['gaps']):
                item['gaps'].append('经营讨论没有可核验的解释，不推断原因')
        item['status']='partial' if item['gaps'] else 'ok'
    expected=[i['tag'] for i in items if i['tag'] in state['visible'] and state['discussion']
              and (not state['screening'] or i.get('income_up_profit_down'))]
    require(state['targets']==expected,'经营筛选集合错误')
    risk_scope=expected if state['dependent'] else (list(state['visible']) if state['risks'] else [])
    if state['remaining']:
        risk_scope=[i['tag'] for i in items if i['tag'] in state['visible'] and i.get('income_up_profit_down') is False]
    require(state['risk_targets']==risk_scope,'风险筛选集合错误')
    return dict(items=items,issues=issues,missing=retry,checked=checked,citations=citations)
