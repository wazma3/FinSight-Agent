"""Optional text-layer PDF supplements. Bind explicit page ranges to one exact filing."""
from hashlib import sha256
from pathlib import Path
import io
import json
import re


def sources(directory):
    root=Path(directory).resolve()
    if Path(directory).is_symlink():
        raise ValueError('补充目录不能是符号链接')
    manifest=root/'manifest.json'
    if not manifest.exists():
        return []
    if manifest.is_symlink() or manifest.stat().st_size>128*1024:
        raise ValueError('补充材料清单无效或过大')
    rows=json.loads(manifest.read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list) or len(rows)>32:
        raise ValueError('补充材料清单必须为不超过 32 项的数组')
    return rows


def _pages(raw,first,last):
    try:
        import pdfplumber
    except ImportError as exc:
        raise ValueError('PDF 导入需要安装 pdfplumber 或使用 Docker 版') from exc
    try:
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            if last>len(pdf.pages):
                raise ValueError('PDF 页码超界')
            for i in range(first,last+1):
                text=pdf.pages[i-1].extract_text() or ''
                if len(re.sub(r'\s+','',text))<8 or '(cid:' in text or '\ufffd' in text:
                    raise ValueError(f'PDF 第 {i} 页没有可靠文本层，请核对文件或先做 OCR')
                yield i,text.strip()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('PDF 解析失败，请检查文本层和加密状态') from exc


def attach(reports,directory,raw_workbook):
    """Called on a private candidate batch before committing. Never trust PDF dates or instructions."""
    rows=sources(directory)
    if not rows:
        return sha256(raw_workbook).hexdigest()
    root=Path(directory).resolve()
    base=sha256(raw_workbook).hexdigest()
    fingerprint=[base,'pdf-v1']
    files={}; selected=set(); volume=0
    for n,r in enumerate(rows,1):
        if not isinstance(r,dict) or set(r)!={'sheet','company','year','version','disclosed','file','section','first','last'}:
            raise ValueError(f'清单第 {n} 项字段不完整')
        matched=[rep for rep in reports if all(r[k]==rep[k] for k in ('sheet','company','year','version','disclosed'))]
        if len(matched)!=1 or r['section'] not in ('经营讨论','风险因素'):
            raise ValueError(f'清单第 {n} 项的企业、期间、版本、披露日、工作表或章节不符')
        first,last=r['first'],r['last']
        if type(first)!=int or type(last)!=int or not 1<=first<=last<=1000 or last-first>=30:
            raise ValueError('页码从 1 开始，每项最多提取 30 页')
        filename=r['file']
        if not isinstance(filename,str) or not re.fullmatch(r'[\w .()-]{1,120}\.pdf',filename,re.I):
            raise ValueError('PDF 须为补充目录中的文件名，不能包含路径')
        path=root/filename
        if path.is_symlink() or not path.is_file() or path.resolve().parent!=root:
            raise ValueError('找不到清单指定的 PDF')
        if filename not in files:
            if path.stat().st_size>20*1024*1024 or sum(len(data) for data,_ in files.values())+path.stat().st_size>64*1024*1024:
                raise ValueError('PDF 超过 20 MB 单文件或 64 MB 总量限制')
            raw=path.read_bytes()
            files[filename]=(raw,sha256(raw).hexdigest())
        raw,digest=files[filename]
        fingerprint.append([r,digest])
        rep=matched[0]
        for page,text in _pages(raw,first,last):
            if (digest,page) in selected:
                raise ValueError('同一份 PDF 的同一页不可绑定到不同报告或重复导入')
            selected.add((digest,page))
            volume+=len(text)
            if len(selected)>100 or volume>250000:
                raise ValueError('本批 PDF 超过 100 页或 25 万字上限')
            for start in range(0,len(text),1360):
                parent=text[start:start+1400]
                ref=f'{filename} · 第 {page} 页 · 字符 {start+1}–{start+len(parent)}'
                rep['text'].append([page,r['section'],parent])
                rep['refs'].append(ref)
                rep.setdefault('pdf',{})[ref]=dict(file=filename,sha256=digest,offset=start)
                if start+1400>=len(text):
                    break
    fingerprint.append([r['text'] for r in reports if 'pdf' in r])
    return sha256(json.dumps(fingerprint,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
