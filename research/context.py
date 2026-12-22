"""Resolve follow-ups locally using a bounded structured frame, never a transcript prompt."""
from decimal import Decimal
import re

from research.engine import validate, FOCUS
from research.retrieval import ALIASES

MAX_DEPTH = 32
SCREEN = re.compile(r'增收不增利|增收但.*(?:利润|归母).*(?:降|减少|下滑)|(?:营收|营业收入).*(?:增|涨|上升).*利润.*(?:降|减少|下滑)')
ALL = r'全部企业|全部公司|所有企业|所有公司|原来所有公司|最初的公司|全组|原组|最初那几家'
REST = r'(?:其余|剩余|未入选|未命中|其他|另外)的?(?:公司|企业|几家|两家|一家|那家)|(?:其余|剩余|未入选|未命中)(?:的)?(?=呢|[？?]|$)'
MATCH = r'(?<!未)(?:刚才|上轮|之前)?(?:筛出|筛选出|入选|命中|符合条件|符合筛选)(?:的)?(?:企业|公司|那几家|两家)?'
PLURAL = r'它们|他们|这几家|这些公司|这些企业|上述企业|上述公司|这两家|这三家|这两家公司|这两家企业|上述两家|那两家'
SINGULAR = r'这家公司|这家企业|该公司|该企业|那家|(?<!其)它(?!们)'
LEADER = r'(?:上轮|刚才)?(营业收入|营收|营业成本|归母净利润|毛利率|毛利)?最高的?(?:那家公司|那家|一家|公司|企业)'
# Restrict free-form subjects to known companies and recognizable financial phrases.
RISK_TERMS = sorted({term for group in ALIASES for term in group},key=len,reverse=True)
PREFIX = re.compile(r'请问|告诉我|帮我|查一下|请|再|看|查|一下|分析|比较|对比|分别|有哪些|有什么|还有|有何|有|'
                    r'面临|披露|存在|可能|主要|相关|本期|年报|本年|报告期|各家|全部|哪个|哪些|哪家|企业|公司|谁|'
                    r'上轮|本轮|情况|同比|变化|如何|怎样|多少|为什么|原因|具体|什么|是否|受|影响|解释|为啥|'
                    r'人民币|外币|违约|回款|政策|信用|利率|担保|诉讼|应收|出口|地震|自然灾害|价格波动|市场|其他|'
                    r'还有什么|及其|和|与|及|的|了|都|又|还|按|从|，|、|,|\s|'+'|'.join(map(re.escape,RISK_TERMS)))
TOPIC = re.compile('营收|营业收入|营业成本|成本|归母|毛利|风险|经营|增收|净利润|利润')


def screen_of(report):
    req=report['request']
    if req['focus'] not in ('agent','team') or not SCREEN.search(req['question']):
        return None
    # Unavailable reports do not count as a negative screen.
    return {key:[i['company'] for i in report['items'] if i.get('income_up_profit_down') is flag]
            for key,flag in [('matched',True),('remaining',False)]}


def resolve(parent, prior, question, records):
    """Only a server-loaded, completed result can supply the frame or the eligible universe."""
    if not isinstance(question,str) or not question.strip() or len(question)>240 or any(ord(c)<32 for c in question):
        raise ValueError('追问须为 1 至 240 字的单行文本')
    raw=question.strip(); q=raw
    report=parent['result']; req=report['request']; year=req['year']
    if parent['revision']!=report['revision'] or req!=parent['request']:
        raise ValueError('历史报告与任务不一致，请新建研究')
    root=prior['root'] if prior else parent['id']
    universe=prior['universe'] if prior else req['companies']
    turn=prior['turn']+1 if prior else 2
    if turn>MAX_DEPTH:
        raise ValueError('此分支已达 32 轮，请新建研究')
    catalog={r['company'] for r in records}
    if any(n in raw and n not in universe for n in catalog):
        raise ValueError('所问企业不在本次研究的初始范围，请新建研究')
    q=re.sub(r'(?:与|和|跟)(?:上一年|上年|前一年|去年)(?:同期)?(?:相比|对比|比较)','同比',q)
    q=re.sub(r'(?:(?<!比)较|(?<!对)比|相比|相较于|相较)(?:上一年|上年|前一年|去年)(?:同期)?','同比',q)
    if re.search(r'(?:(?<!对)比|(?<!比)较|相比|相较于)\s*(?:19|20|21)\d{2}',q):
        raise ValueError('跨年度比较请用“较上年”查看同比，或只指定年报年度')
    if re.search(r'截至|截止|\d{4}[-/.年]\d{1,2}|今年|去年|明年|近[几两三四五\d]年|跨年|历年|最近|最新|下一年|下年|上上年|前一年以外',q):
        raise ValueError('追问沿用原批次和截止日。请写明确年报年度，或新建研究更换口径')
    years=set(map(int,re.findall(r'(?<!\d)(?:19|20|21)\d{2}(?!\d)',q)))
    if re.search(r'上一年|上年|上一个年度|上一年度|前一年',q):
        years.add(year-1)
    if len(years)>1:
        raise ValueError('一次只能切换到一个年报年度')
    if years:
        year=next(iter(years))
        if year not in {r['year'] for r in records if r['company'] in universe}:
            raise ValueError('原批次没有该年度的年报，请更换年度')
        q=re.sub(r'(?:19|20|21)\d{2}(?:年度|年报|年)?|上一个年度|上一年度|上一年|上年|前一年','',q)
    screen=screen_of(report)
    screened=screen is not None
    if screen is not None:
        screen.update(source=parent['id'],year=req['year'])
    elif prior:
        screen=prior['screen']
    # A new screening question is evaluated on the current group, not on its old hits.
    fresh=bool(SCREEN.search(q))
    explicit=[n for n in universe if n in q]
    scopes=[]
    if explicit:
        scopes.append('named')
    if re.search(ALL,q):
        scopes.append('all')
    if not fresh:
        for name,pattern in [('remaining',REST),('matched',MATCH),('leader',LEADER)]:
            if re.search(pattern,q):
                scopes.append(name)
    if len(scopes)>1 or re.search(r'除了|除外|排除|不包括|前者|后者|第[一二三四五六\d]家|最低的那家',q):
        raise ValueError('企业指代不明确，请只写要查询的公司全名')
    scope=scopes[0] if scopes else 'current'
    switch_only=bool(years and not TOPIC.search(q) and not re.search(PLURAL,q))
    if scope=='current' and not fresh and screened and not switch_only:
        scope='matched'
    if scope=='named':
        names=explicit; reason='明确指定企业'
    elif scope=='all':
        names=universe; reason='恢复首轮全部企业'
    elif scope in ('matched','remaining'):
        if screen is None:
            raise ValueError('此分支还没有企业筛选结果，请先筛选或指定企业全名')
        names=screen[scope]
        reason=f"{screen['year']} 年筛选"+('命中企业' if scope=='matched' else '明确未命中企业')
    elif scope=='leader':
        rows=report['items']
        leader=re.search(LEADER,q)
        metric=leader.group(1)
        if not metric:
            if report['mode']!='margin' or q[:leader.start()].strip(' ，,'):
                raise ValueError('请明确排名指标，例如“毛利率最高的那家”')
            metric='毛利率'
        if metric=='营收':
            metric='营业收入'
        if years and year!=req['year']:
            raise ValueError('请先切换年报年度再按该年度排名追问')
        if len(rows)<2 or not all(i['metrics'].get(metric,{}).get('value') is not None for i in rows):
            raise ValueError(f'上轮没有可比的{metric}排名，请先比较该指标')
        values=[Decimal(i['metrics'][metric]['value']) for i in rows]
        names=[i['company'] for i,m in zip(rows,values) if m==max(values)]
        if len(names)!=1:
            raise ValueError(f'最高{metric}并列，请指定企业全名')
        reason=f'上轮{metric}最高的企业'
    else:
        names=req['companies']; reason='沿用上轮企业'
    if not names:
        raise ValueError('该筛选范围没有可确认的企业，请指定公司全名或写“全组”')
    for count,pattern in [(2,'这两家|上述两家|那两家'),(3,'这三家')]:
        if re.search(pattern,q) and len(names)!=count:
            raise ValueError('所指企业数量与记录不一致，请写公司全名')
    if re.search(r'(?<!其)它(?!们)|这家公司|该企业|该公司|这家企业',q) and len(names)!=1:
        raise ValueError('请明确是哪一家企业')
    if scope not in ('leader','remaining') and re.search(r'那家|这家(?![公企])',q) and len(names)>1:
        raise ValueError('请明确是哪一家企业')
    for name in sorted(explicit,key=len,reverse=True):
        q=q.replace(name,'')
    patterns=[ALL,PLURAL,SINGULAR] if fresh else [ALL,LEADER,REST,MATCH,PLURAL,SINGULAR]
    q=re.sub('|'.join(patterns),'',q).strip(' ，,。？?！!、')
    q=re.sub(r'^(?:那么|那|再看|再查|请看|再问|换成|改看|换到|改成|看看|只看|只查|其中|的|呢|公司|企业|所面临的|，|、|\s)+','',q)
    q=q.strip(' ，,。？?！!、')
    inherited=False
    if re.search(r'(?:[\u4e00-\u9fff]{2,}(?:股份有限公司|集团|有限公司)|[a-zA-Z]{2,}公司)',q):
        raise ValueError('请使用初始研究中企业的完整名称')
    start=TOPIC.search(q)
    if start and PREFIX.sub('',q[:start.start()]):
        raise ValueError('未能确认公司或主题，请使用首轮企业全名及明确的研究指标')
    if start and re.search(r'(?:风险|毛利率|营收|利润|成本)[，,、](?:再看|再查|还有|另查|和|与)?[^，,、]{2,}(?:的|呢|怎么样|如何)$',q):
        raise ValueError('请一次只指定一个明确的研究范围')
    if not start:
        if re.fullmatch(r'(?:呢|怎么样|如何|情况呢|又如何|还有呢|再比较|再对比|继续比较|比较|对比|和|与|及|也一样|也查一下)*',q) and (years or scopes):
            q=req['question'] or FOCUS[report['mode']]
            for name in sorted(universe,key=len,reverse=True):
                q=q.replace(name,'')
            q=re.sub(r'(?:19|20|21)\d{2}(?:年度|年报|年)?','',q)
            if not scopes and switch_only:
                names=req['companies']; reason='沿用上轮研究范围，按新年度重新计算'
            inherited=True
        elif re.fullmatch(r'(?:为什么|原因呢|怎么解释|原因是什么|年报怎么解释|为什么呢)',q) and report['mode']=='full':
            q='归母净利润变化的原因是什么'
        else:
            raise ValueError('请说明研究主题，例如“它们有什么汇率风险？”或“全组毛利率呢？”')
    data=validate(dict(companies=names,year=year,as_of=req['as_of'],focus='team',question=q),catalog,followup=True)
    context=dict(root=root,parent=parent['id'],turn=turn,universe=universe,screen=screen,
                 original=raw,reason=reason,inherited_topic=inherited,scope=scope)
    return data,context


def summarize(report):
    """For a direct metric follow-up, lead with its values, not the default margin ranking."""
    q=report['request']['question']
    if report['execution']['strategy']=='no_data':
        return
    if report['mode']=='risk':
        rows=[]
        for item in report['items']:
            evidence=[e for e in item['evidence'] if e['section']=='风险因素']
            if evidence:
                rows.append(item['company']+'：'+' '.join(e['match']['excerpt']+' ['+e['id']+']' for e in evidence))
            else:
                rows.append(item['company']+'：'+('；'.join(item['gaps']) or '没有可引用的匹配原文')+'。')
        report['summary']=' '.join(rows)+' 风险披露不代表损失已经发生。'
        return
    if report['mode']!='full' or SCREEN.search(q) or '风险' in q or '经营' in q:
        return
    keys=[key for key,pattern in (('营业收入','营收|营业收入'),('归母净利润','归母|净利润|利润'),
                                  ('营业成本','营业成本'),('毛利','毛利(?!率)'),('毛利率','毛利率'))
          if re.search(pattern,q)]
    if not keys:
        return
    facts=[]
    for key in keys:
        for item in report['items']:
            metric=item['metrics'].get(key)
            if metric:
                refs=', '.join(metric['refs'])
                facts.append(f"{item['company']} {key} {metric['current']}，变动 {metric['change']} [{refs}]")
            else:
                facts.append(f"{item['company']} 缺少可用的{key}数据")
    report['summary']='；'.join(facts)+'。'
    if re.search('原因|为什么|解释|为何',q):
        for item in report['items']:
            quotes=[e for e in item['evidence'] if e['section']=='经营讨论']
            report['summary']+=' '+item['company']+'：'+(' '.join(
                e['match']['excerpt']+' ['+e['id']+']' for e in quotes) if quotes else '没有可核验的经营解释。')
    if report['collaboration']['conflicts']:
        report['summary']+=' 已隔离冲突段落，详见复核记录。'
