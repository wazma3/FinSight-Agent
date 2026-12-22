"""Scoped paragraph retrieval. No remote APIs; optional offline dense retrieval and reranking."""
from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata

import agent
from research import vectors

# Expand concepts, not company names, amounts, dates or conclusion polarity.
ALIASES = (
    ('外汇敞口','汇兑损益','币值变化','汇率','外币','汇兑','外汇','货币兑换','结算币种'),
    ('采购','原材料','原料','进货','物料','购料','上游报价','来料'),
    ('供应商','供应链','供方','供货商','供货中断'),
    ('客户集中','客户依赖','客户单一','依赖大客户','大客户','买方集中','下游集中','客户集中度'),
    ('客户','买方','客商'),('订单','订货','接单'),('交付','交货','履约','延期交货'),
    ('库存','存货','库存积压'),('信用风险','客户违约','坏账','应收账款','回款逾期'),
    ('资金链','流动性','偿债','资金周转'),('利率风险','利息波动','利率变动','融资成本','利率','利率波动','基准利率'),
    ('运输','运费','物流开支','物流费用','货运'),('资产减值','减值','跌价准备'),
    ('折旧','固定资产折耗'),('归母净利润','归属于母公司股东的净利润','归属于上市公司股东的净利润'),
    ('营业成本','销售成本','主营业务成本','产品成本','单位成本'),
    ('人工费用','用工支出','人力成本','职工薪酬'),('销量','销售数量','出货量'),
    ('售价','单价','销售价格'),('网络安全','网络攻击','信息泄漏','数据泄露'),
    ('政策变动','政策风险','监管变化'),('环保','环境保护','排放标准'),
)


def clean(text):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',text).casefold())


def expand(terms):
    terms=tuple(dict.fromkeys(clean(x) for x in terms if x))
    additions=[alt for group in ALIASES if any(w in group for w in terms) for alt in group]
    return list(dict.fromkeys([*terms,*additions]))


def risk_query(question,companies):
    q=clean(question)
    for name in sorted(companies,key=len,reverse=True):
        q=q.replace(clean(name),'')
    # Prefer the most specific match when a short term is a substring of it.
    q=q.replace('毛利率','毛利水平').replace('净利率','净利水平')
    candidates={x for group in ALIASES for x in group if x in q}
    candidates.update(x for x in ('价格波动','诉讼','担保','回款','违约','应收','出口') if x in q)
    if candidates:
        return sorted(x for x in candidates if not any(x!=other and x in other for other in candidates)),False
    # Unrecognised specific questions must not fall through to a generic listing.
    if '风险' in q:
        topic=re.split('风险',q,1)[0]
        topic=re.sub(r'20\d\d年?|各家公司|各家企业|所有企业|这几家|每家|不同|各家|各类|全部|具体|什么|面临着|当前|下列|三家|两家|上述|分别|说说|关于|较大|相关|企业|公司|哪些|有何|有什么|是否|存在|面临|披露|报告期|年报|比较|对比|看看|请问|请|列出|分析|一下|所有|可能|主要|综合|经营表现|经营情况|经营|和|与|的|了|有|及|[，。？、：:?!]', '',topic)
        suffix=q.split('风险',1)[1]
        if not topic and re.match(r'^[：:]\w',suffix):
            topic=suffix[1:].rstrip('？?。')
        if len(topic)>=2:
            return [topic],False
    return ['可能','风险','波动'],True


@dataclass(frozen=True)
class Child:
    parent: int
    start: int
    end: int
    text: str


def children(parent,text,limit=220,overlap=32):
    """Character offsets are zero-based, end-exclusive; no crossing pages or workbook cells."""
    if not 0<=overlap<limit//2:
        raise ValueError('分块窗口配置无效')
    start=0
    while start<len(text):
        end=min(len(text),start+limit)
        if end<len(text):
            last=max(text.rfind(c,start+limit//2,end) for c in '。！？；\n')
            if last>=0:
                end=last+1
        yield Child(parent,start,end,text[start:end])
        if end==len(text):
            break
        start=end-overlap


def grams(s):
    return Counter(t[i:i+2] for t in re.findall(r'[\u3400-\u9fffA-Za-z0-9]+',clean(s)) for i in range(len(t)-1))


def sparse(query,texts):
    """Local Chinese character-bigram TF-IDF cosine. This is not a neural embedding."""
    docs=[grams(t) for t in texts]
    df=Counter(key for doc in docs for key in doc)
    def normalize(vec):
        v={k:(1+math.log(n))*(1+math.log((1+len(docs))/(1+df[k]))) for k,n in vec.items()}
        norm=math.sqrt(sum(x*x for x in v.values())) or 1
        return {k:x/norm for k,x in v.items()}
    q=normalize(sum((grams(t) for t in query),Counter()))
    return [sum(q.get(k,0)*x for k,x in normalize(d).items()) for d in docs]


def bm25(words,texts):
    mean=sum(map(len,texts))/max(1,len(texts)) or 1
    weight={w:math.log((len(texts)+1)/(sum(w in t for t in texts)+0.5)) for w in words}
    return [sum(weight[w]*n*2.2/(n+1.2*(0.25+0.75*len(t)/mean)) for w in words if (n:=t.count(w))) for t in texts]


def ranks(scores,threshold=0):
    ordered=sorted((i for i,v in enumerate(scores) if v>threshold),key=lambda i:(-scores[i],i))[:20]
    return {i:pos for pos,i in enumerate(ordered,1)}


def rrf(channels,k=60):
    return {i:sum(1/(k+channel[i]) for channel in channels if i in channel)
            for i in set().union(*(c.keys() for c in channels))}


def retrieve(db,rid,source,section,terms,*,include_all=False,revision='',neural=True):
    """All candidates are taken from one previously authorized, time-filtered source."""
    hits=[]
    raw=list(dict.fromkeys(clean(t) for t in terms if t))
    words=expand(raw)
    parents=[i for i,(_,sec,_) in enumerate(source['text']) if section==sec]
    chunks=[ch for i in parents for ch in children(i,source['text'][i][2])]
    summary=dict(section=section,parents=len(parents),chunks=len(chunks),terms=raw,expanded=words,
                 backend='BM25 + TF-IDF / RRF',rerank='词项覆盖',fallback=[],returned=0)
    if not chunks or not words:
        summary.update(backend='无可检索段落',rerank='未执行')
        return hits,summary
    # Independently validate the SQL-side parent candidates against this snapshot.
    seeds=agent.search(db,rid,section,raw,include_all=include_all)
    trusted={(source['text'][i][0],source['text'][i][2]) for i in parents}
    if any((p,t) not in trusted for p,t in seeds):
        raise ValueError('检索内容与原文不一致')
    original=[c.text for c in chunks]
    texts=[clean(t) for t in original]
    if '利率' in words and section=='风险因素':
        texts=[t.replace('毛利率','毛利水平').replace('净利率','净利水平') for t in texts]
    channels={'bm25':ranks(bm25(words,texts)),'tfidf':ranks(sparse(words,texts),0.015)}
    query='；'.join(raw)
    if neural and vectors.enabled():
        scope=(revision,source['sheet'],source['version'],source['disclosed'],section)
        dense,backend,notes=vectors.similarity(scope,query,original)
        summary['fallback'].extend(notes)
        if dense is not None:
            channels['dense']=ranks(dense,0.55)
            summary['backend']='BM25 + TF-IDF + '+backend+' / RRF'
    fusion=rrf(list(channels.values()))
    # Do not publish a specific citation just because it has the nearest vector.
    # A curated synonym or original term must occur in the child. Generic risk listing is explicit.
    eligible=[i for i,t in enumerate(texts) if include_all or (i in fusion and any(w in t for w in words))]
    seed_order={value:j for j,value in enumerate(seeds)}
    def order(i):
        ch=chunks[i]
        page,_,text=source['text'][ch.parent]
        return (sum(w in texts[i] for w in raw),fusion.get(i,0),
                sum(w in texts[i] for w in words),-seed_order.get((page,text),1000),-i)
    ranked=sorted(eligible,key=order,reverse=True)
    if neural and vectors.rerank_enabled() and len(ranked)>1:
        top=ranked[:12]
        scores,notes=vectors.rerank(query,[original[i] for i in top])
        summary['fallback'].extend(notes)
        if scores is not None:
            ranked=[i for _,i in sorted(zip(scores,top),key=lambda x:-x[0])]+ranked[12:]
            summary['rerank']='BGE CrossEncoder'
    seen=set()
    for i in ranked:
        child=chunks[i]
        pos=child.parent
        page,sec,text=source['text'][pos]
        # Prefer the original parent for display. Store the exact child and its source offsets too.
        if clean(text) in seen:
            continue
        seen.add(clean(text))
        if text[child.start:child.end]!=child.text or sec!=section or not source['refs'][pos]:
            raise ValueError('子段原文定位失败')
        hits.append(dict(parent=pos,page=page,cell=source['refs'][pos],section=sec,text=text,
                         match=dict(start=child.start,end=child.end,excerpt=child.text,
                                    ranks={k:v[i] for k,v in channels.items() if i in v},
                                    rrf=round(fusion.get(i,0),6),terms=[w for w in words if w in texts[i]])))
        if len(hits)>=4:
            break
    summary['returned']=len(hits)
    return hits,summary
