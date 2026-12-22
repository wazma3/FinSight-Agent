"""本地财报助手：工具只读，数值不经语言模型。样本仅用于教学。"""
import math
import os
import re
from collections import Counter
from contextlib import closing
from datetime import date
from decimal import Decimal as D, ROUND_HALF_UP
from decimal import localcontext
from functools import lru_cache
from ingest import Catalog, KEYS, UNITS, load_db

REVENUE, COST, PROFIT = KEYS
SAMPLES = ['营收增长，归母净利润为什么下降？', '毛利率同比变化了多少？', '归母净利润是多少？', '年报披露了哪些风险？']


@lru_cache(maxsize=1)
def default_catalog():
    return Catalog()


def route(q, trace):
    # 配置后仅将问题交给模型分类；不提供原始材料、业务权限或 SQL。
    if os.getenv('FIN_MODEL') and os.getenv('FIN_API_KEY'):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ['FIN_API_KEY'],
                            base_url=os.getenv('FIN_BASE_URL', 'https://api.openai.com/v1'),
                            timeout=8, max_retries=0)
            with client:
                res = client.chat.completions.create(model=os.environ['FIN_MODEL'], messages=[
                    {'role':'system','content':'财报意图分类。经营原因返回 why，风险原文 risk，指标对比 metric，其他 unknown。只输出一个英文标签。'},
                    {'role':'user','content':q}])
            tag = res.choices[0].message.content.strip()
            if tag in ('why', 'risk', 'metric'):
                trace.append('模型分类')
                return tag
        except Exception:
            pass  # 不把凭证或供应商报错写入客户端
        trace.append('模型不可用或分类无效，切回本地规则')
    if '风险' in q:
        return 'risk'
    if re.search('为什么|原因|为何|归因|怎么回事|增收不增利', q):
        return 'why'
    return 'metric'


def fmt(value):
    if value and abs(value)<D('0.005'):
        return format(value, '.4g')
    return format(value.quantize(D('0.01'), rounding=ROUND_HALF_UP), ',.2f')


def change(prev, curr, ratio=False):
    if prev is None or curr is None:
        return '无法计算'
    if ratio:
        return f'{fmt(curr-prev)} 个百分点'
    if prev <= 0:
        return '基数非正，仅列差额 ' + fmt(curr-prev) + ' 亿元'
    return fmt((curr-prev)*100/prev) + '%'


def facts(db, rid, unit):
    return {k: (D(p)*UNITS[unit], D(c)*UNITS[unit]) for k,p,c in db.execute(
        'SELECT item,previous,current FROM fact WHERE rid=?', (rid,)) if k in KEYS}


def search(db, rid, section, words, *, include_all=False):
    """对同一可见报告和章节中的段落按 BM25 排序，词表取自查询关键词。"""
    docs = db.execute('SELECT page,quote FROM passage WHERE rid=? AND section=? ORDER BY page,cell',
                      (rid,section)).fetchall()
    if not docs:
        return []
    n = len(docs)
    mean_len = sum(len(t) for _,t in docs) / n
    freq = Counter(w for _,t in docs for w in words if w in t)
    def score(doc):
        text = doc[1]
        total = 0.0
        for w in words:
            tf = text.count(w)
            if tf:
                idf = math.log(1 + (n-freq[w]+0.5)/(freq[w]+0.5))
                total += idf*tf*2.2/(tf+1.2*(0.25+0.75*len(text)/mean_len))
        return total
    ranked = sorted(docs,key=score,reverse=True)
    return [doc for doc in ranked if include_all or score(doc)>0][:4]


def verify(db, rid, result):
    """逐条回查原始记录和引用编号；只接受本次报告中的证据。"""
    sheet, unit, page, year = db.execute(
        'SELECT sheet,unit,page,year FROM report WHERE id=?',(rid,)).fetchone()
    locations = {}
    for key,pg,section,quote in result['evidence']:
        if key in locations:
            return False
        if key.startswith('F'):
            k = section.removeprefix('合并利润表 · ')
            row = db.execute('SELECT previous,current FROM fact WHERE rid=? AND item=?',(rid,k)).fetchone()
            if not row or k not in KEYS or page!=pg or key!='F'+str(KEYS.index(k)+1):
                return False
            a,b = row
            if quote!=f'{year-1} 年 {a} {unit}；{year} 年 {b} {unit}':
                return False
            index = KEYS.index(k)+9
            cell = f'B{index}:C{index}'
        else:
            row = db.execute('SELECT cell FROM passage WHERE rid=? AND page=? AND section=? AND quote=?',
                             (rid,pg,section,quote)).fetchone()
            if not row:
                return False
            cell = row[0]
        locations[key] = cell if '.pdf ·' in cell.lower() else (f'{sheet}!{cell}' if cell else sheet)
    refs = {tag.strip() for row in result['rows'] for tag in row[-1].split(',')}
    for line in result['lines']:
        citation = re.search(r'\[([FRT]\d+(?:, [FRT]\d+)*)\]$',line)
        if citation:
            refs.update(citation.group(1).split(', '))
    if refs!=set(locations):
        return False
    result['locations'] = locations
    result['sheet'] = sheet
    result['trace'].append('回查原表与引用编号')
    return True


def ask(question, company='澄川制造', year=2024, as_of=None, reports=None, *, catalog=None):
    if reports is not None:  # 小型单元测试可使用独立夹具，不会写入工作簿索引。
        db = load_db(reports)
        meta = {'companies':[r['company'] for r in reports], 'revision':'fixture'}
    else:
        db,meta = (catalog or default_catalog()).connect()
    with closing(db), localcontext() as ctx:
        ctx.prec = 64
        result = _run(question, company, year, as_of, db, meta['companies'])
        result['revision'] = meta['revision']
        rid = result.pop('_rid',None)
        if rid is not None and result['evidence'] and not verify(db,rid,result):
            result.update(status='conflict', rows=[], evidence=[], lines=['证据未通过回查，本次不发布结论。'])
        return result


def _run(question, company, year, as_of, db, companies):
    q = question.strip()
    cutoff = date.today().isoformat() if as_of is None else date.fromisoformat(as_of).isoformat()
    trace = ['检查公司与披露时点']
    out = dict(status='ok', lines=[], rows=[], evidence=[], trace=trace, company=company,
               year=year, as_of=cutoff, simulated=True)

    def stop(message, status='clarify'):
        out.update(status=status, lines=[message])
        return out

    if not q or len(q)>300:
        return stop('请输入 1 至 300 字的问题。')
    if re.search('买入|卖出|下单|荐股|预测|股价|持仓|估值|市盈率|买卖|交易建议',q):
        return stop('只支持历史年报研究，不提供交易、预测或估值。','unsupported')
    if re.search('季度|季报|半年|单季|(?<!归属于)母公司|扣非|环比|现金流|负债|净利率|ROE|Q[1-4]',q,re.I):
        return stop('目前只支持年度合并口径的营收、成本、毛利、毛利率、归母净利润和风险摘录。','unsupported')
    if '净利润' in q and '归母' not in q and '归属于' not in q:
        return stop('请确认是否指归母净利润。样本不含合并净利润总额。')
    other_name = re.search(r'[\u4e00-\u9fa5]{2,}(?:股份|集团|银行|证券|有限公司)|(?<!\d)\d{6}(?!\d)', q.replace(company, ''))
    other_sample = any(c in q and c != company for c in companies)
    other_year = any(int(y) != year for y in re.findall(r'20\d\d', q))
    if other_name or other_sample or other_year:
        return stop('问题与所选公司或年度不一致。请用选择框指定一家企业和一个目标年，系统自动对比上年。')
    if re.search('截至|截止|今年|去年|最新',q):
        return stop('请在筛选栏设定年度和截止日，问题中不再填写相对日期或截止日。')
    versions = db.execute('''SELECT id,disclosed,version,unit,page FROM report
        WHERE company=? AND year=? AND disclosed<=? AND scope='合并'
        ORDER BY disclosed DESC LIMIT 2''', (company,year,cutoff)).fetchall()
    if not versions:
        return stop('截至所选日期，样本库没有可用的该年度合并年报。','unavailable')
    if len(versions)>1 and versions[0][1]==versions[1][1]:
        return stop('存在同日多个版本，无法确认有效版本，暂停引用。','conflict')
    rid, disclosed, version, unit, page = versions[0]
    out['_rid'] = rid
    out['report'] = f'{company} {year} 年度模拟年报 · {version} · {disclosed} 披露'
    intent = route(q, trace)
    out['intent'] = intent
    trace.append({'metric':'指标查询','why':'经营归因','risk':'风险摘录'}[intent])
    if intent=='risk':
        trace.append('检索风险因素')
        from research.retrieval import risk_query,expand
        terms,generic=risk_query(q,[company])
        words=expand(terms)
        if '利率' in words:
            words=[w for w in words if w!='利率']+['市场利率','借款利率','贷款利率','浮动利率']
        hits=search(db,rid,'风险因素',words,include_all=generic)
        if not hits:
            return stop('当前报告未检索到相应的风险原文。','partial')
        for i,(p,t) in enumerate(hits,1):
            out['evidence'].append([f'R{i}', p, '风险因素', t])
            out['lines'].append(f'报告摘录：“{t}” [R{i}]')
        return out
    selected = [k for k,pattern in [(REVENUE,'营收|营业收入|增收'),(COST,'成本'),('毛利率','毛利率'),
                ('毛利','毛利(?!率)'),(PROFIT,'归母|归属于|增收不增利')] if re.search(pattern,q)]
    if not selected:
        return stop('请指定指标，如“毛利率同比变化了多少？”或询问年报披露的风险。')
    if intent=='why' and not (PROFIT in selected or '毛利率' in selected or COST in selected or '毛利' in selected):
        return stop('当前归因工具只分析成本、毛利及归母净利润变化。单查营收请改问“营收同比变化多少？”')
    trace.append('查询合并利润表')
    values = facts(db, rid, unit)
    need = list(KEYS) if intent=='why' else [k for k in KEYS if k in selected or
            (k!=PROFIT and ('毛利率' in selected or '毛利' in selected))]
    missing = [k for k in need if k not in values]
    if missing:
        out['status']='partial'
        out['lines'].append('缺少'+ '、'.join(missing) + '，仅展示可核对项目。')
    for k in need:
        if k in values:
            a,b = db.execute('SELECT previous,current FROM fact WHERE rid=? AND item=?',(rid,k)).fetchone()
            out['evidence'].append(['F'+str(KEYS.index(k)+1),page,'合并利润表 · '+k,
                f'{year-1} 年 {a} {unit}；{year} 年 {b} {unit}'])
    trace.append('按原始精度复算')
    if REVENUE in values and COST in values:
        values['毛利']=tuple(a-b for a,b in zip(values[REVENUE],values[COST]))
        values['毛利率']=tuple(m*100/r if r>0 else None for m,r in zip(values['毛利'],values[REVENUE]))
    for k in ([REVENUE,COST,'毛利','毛利率',PROFIT] if intent=='why' else selected):
        if k not in values:
            continue
        a,b=values[k]
        pct = k=='毛利率'
        suffix='%' if pct else ' 亿'
        ref='F'+str(KEYS.index(k)+1) if k in KEYS else 'F1, F2'
        row=[k,*(fmt(v)+suffix if v is not None else '无法计算' for v in (a,b)),change(a,b,pct),ref]
        out['rows'].append(row)
        if None in (a,b):
            out['status']='partial'
            out['lines'].append('营业收入非正，对应期间不计算毛利率。')
    if intent=='metric':
        if out['rows']:
            out['lines'].append('金额统一为人民币亿元。金额指标比较同比增幅，毛利率比较百分点。')
        return out
    if missing:
        return out
    r,c,p=(values[k] for k in KEYS)
    dr,dc,dp=(b-a for a,b in (r,c,p))
    if re.search('增收不增利|(?:营收|营业收入).*(增长|上升|涨|增).*归母.*(下降|降|下滑|跌)',q) and not (dr>0 and dp<0):
        out['lines'].append('数据不符合“营收增长、归母净利润下降”的前提，请核对上表。[F1, F3]')
        return out
    def delta(v):
        return ('增加' if v>0 else '减少')+fmt(abs(v))+' 亿元' if v else '持平'
    out['lines'].append(f'营业收入{delta(dr)}，营业成本{delta(dc)}，因此毛利{delta(dr-dc)}。[F1, F2]')
    out['lines'].append(f'归母净利润{delta(dp)}。仅凭毛利和净利润的变化，无法量化各因素对归母净利润的贡献。[F3]')
    trace.append('按章节检索经营讨论（BM25）')
    hits=search(db,rid,'经营讨论',['毛利变动','归母净利润变动'])
    if not hits:
        trace.append('补查一次：营业成本与原料')
        hits=search(db,rid,'经营讨论',['营业成本','原料','采购','运费','成本上升','单位成本','减值','费用'])
    if hits:
        for i,(pg,t) in enumerate(hits,1):
            out['evidence'].append([f'T{i}',pg,'经营讨论',t])
            out['lines'].append(f'相关原文：“{t}” [T{i}]')
    else:
        out['status']='partial'
        out['lines'].append('本报告没有检索到足够的经营解释，不推断具体原因。')
    return out
