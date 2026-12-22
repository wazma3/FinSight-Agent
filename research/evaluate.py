"""Run `python -m research.evaluate` against the included, synthetic workbook, without model calls."""
import argparse
from contextlib import closing
import json
from math import log2
from pathlib import Path

import agent
from ingest import BOOK, load_db, parse_book
from research import planner, retrieval

# Judgments refer to the unmodified synthetic workbook, not customer reports.
# Each case specifies a report name, a Chinese risk query, and relevant cell IDs.
CASES = [
    ('澄川制造_2024','比较汇率风险',['C22']),
    ('澄川制造_2024','汇兑损益风险',['C22']),
    ('澄川制造_2024','比较各家外汇敞口风险',['C22']),
    ('澄川制造_2024','原料采购风险',['C21']),
    ('澄川制造_2024','上游报价风险',['C21']),
    ('澄川制造_2024','供货商风险',['C21']),
    ('澄川制造_2024','列出所有风险',['C21','C22']),
    ('澄川制造_2024','网络安全风险',[]),
    ('澄川制造_2024','偿债风险',[]),
    ('澄川制造_2024','客户集中风险',[]),
    ('青屿设备_2024','外汇风险',['C21']),
    ('青屿设备_2024','汇率风险',['C21']),
    ('青屿设备_2024','订单调整风险',[]),
    ('青屿设备_2024','法律诉讼风险',[]),
    ('岚石科技_2024','客户集中风险',['C21']),
    ('岚石科技_2024','比较各家汇率风险',[]),
    ('岚石科技_2024','交货风险',['C21']),
    ('岚石科技_2024','环保风险',[]),
    ('澄川制造_2023','物料风险',['C21']),
    ('澄川制造_2023','汇率风险',[]),
    ('青屿设备_2023','币值变化风险',['C21']),
    ('岚石科技_2023','订货风险',['C21']),
    ('岚石科技_2023','采购风险',[]),
    ('岚石科技_2023','汇兑损益风险',[]),
]


def metrics(rows,k=3):
    positives=[r for r in rows if r['gold']]
    negatives=[r for r in rows if not r['gold']]
    recall=mrr=ndcg=precision=0
    for row in positives:
        gold=set(row['gold'])
        found=row['predicted'][:k]
        positions=[i for i,ref in enumerate(found,1) if ref in gold]
        recall+=len(positions)/len(gold)
        precision+=len(positions)/max(1,len(found))
        mrr+=1/positions[0] if positions else 0
        ideal=sum(1/log2(i+1) for i in range(1,min(k,len(gold))+1))
        ndcg+=sum(1/log2(i+1) for i in positions)/ideal
    count=len(positives) or 1
    return {'answerable':len(positives),'unanswerable':len(negatives),f'recall@{k}':round(recall/count,4),
            f'precision_returned@{k}':round(precision/count,4),f'mrr@{k}':round(mrr/count,4),
            f'ndcg@{k}':round(ndcg/count,4),'correct_abstentions':sum(not r['predicted'] for r in negatives)}


def evaluate(path=BOOK):
    records=parse_book(Path(path).read_bytes())
    lookup={r['sheet']:i for i,r in enumerate(records)}
    results={'v2.1':[],'v3-local':[]}
    with closing(load_db(records)) as db:
        for sheet,q,gold in CASES:
            rid=lookup[sheet];r=records[rid]
            original=[t for t in planner.RISK_TERMS if t in q]
            baseline=agent.search(db,rid,'风险因素',original or ['风险','可能','波动'],include_all=not original)
            before=[r['refs'][r['text'].index([page,'风险因素',text])] for page,text in baseline]
            terms,broad=retrieval.risk_query(q,[r['company']])
            after,_=retrieval.retrieve(db,rid,r,'风险因素',terms,include_all=broad,neural=False)
            for version,values in [('v2.1',before),('v3-local',[e['cell'] for e in after])]:
                results[version].append(dict(sheet=sheet,query=q,gold=gold,predicted=values))
    return {name:{'scores':metrics(rows),'cases':rows} for name,rows in results.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='模拟模板固定回归题；不是盲测结果。')
    parser.add_argument('--details',action='store_true',help='打印逐题引用与参考答案')
    args=parser.parse_args()
    result=evaluate()
    print(json.dumps(result if args.details else {k:v['scores'] for k,v in result.items()},ensure_ascii=False,indent=2))
