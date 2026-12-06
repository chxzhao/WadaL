"""Monthly French Library parser. Decode portfolios and each model’s own RF and SMB."""
import csv,re,hashlib
from pathlib import Path
import numpy as np
MONTH=re.compile(r'^\s*(\d{6})\s*,')
KEYS=['dates','assets','returns','F3','F5','RF3','RF5','Y3','Y5']
COMPONENTS=[('SizeBM25','25_Portfolios_5x5'),('SizeOP25','25_Portfolios_ME_OP_5x5'),('SizeInv25','25_Portfolios_ME_INV_5x5'),('SizeMom25','25_Portfolios_ME_Prior_12_2')]
CONFIG=[
 dict(id='SizeOP100_EW',N=100,weight='Equal',stem='100_Portfolios_ME_OP_10x10',start='1964-01',end='2025-12'),
 dict(id='SizeOP100_VW',N=100,weight='Value',stem='100_Portfolios_ME_OP_10x10',start='1964-01',end='2025-12'),
 dict(id='SizeInv100_EW',N=100,weight='Equal',stem='100_Portfolios_ME_INV_10x10',start='1993-01',end='2025-12'),
 dict(id='SizeInv100_VW',N=100,weight='Value',stem='100_Portfolios_ME_INV_10x10',start='1993-01',end='2025-12'),
 dict(id='Industry49_VW',N=49,weight='Value',stem='49_Industry_Portfolios',start='1970-01',end='2025-12'),
 dict(id='Characteristic100_VW',N=100,weight='Value',stem=None,start='1993-01',end='2025-12'),
]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def months(start,end):
    y,m=map(int,start.split('-'));out=[]
    while f'{y:04d}-{m:02d}'<=end:
        out.append(f'{y:04d}-{m:02d}');m+=1
        if m==13:y+=1;m=1
    return np.array(out)
def read_block(source,weight=None):
    path=Path(source['local_csv']);lines=path.read_text(encoding='utf-8-sig').splitlines()
    if weight:
        title=f'Average {weight} Weighted Returns -- Monthly'
        pos=[i for i,s in enumerate(lines) if s.strip().casefold()==title.casefold()];assert len(pos)==1
        ti=pos[0];first=next(i for i in range(ti+1,len(lines)) if MONTH.match(lines[i]))
    else:
        title='First monthly factor block';ti=None;first=next(i for i,s in enumerate(lines) if MONTH.match(s))
    h=first-1
    while not lines[h].strip():h-=1
    labels=[x.strip() for x in next(csv.reader([lines[h]]))[1:]]
    dates=[];rows=[]
    for line in lines[first:]:
        match=MONTH.match(line)
        if match is None:break
        fields=next(csv.reader([line]));assert len(fields)==len(labels)+1
        d=fields[0].strip();dates.append(d[:4]+'-'+d[4:]);rows.append([float(v) for v in fields[1:]])
    dates=np.array(dates);values=np.array(rows)
    assert np.array_equal(dates,months(str(dates[0]),str(dates[-1])))
    assert len(set(labels))==len(labels)
    return dict(dates=dates,labels=labels,percent=values,meta=dict(local_csv=source['local_csv'],csv_sha256=sha(path),
        title=title,title_line_1based=ti+1 if ti is not None else None,header_line_1based=h+1,first_data_line_1based=first+1,
        source_first_month=str(dates[0]),source_last_month=str(dates[-1]),source_months=len(dates),N=len(labels),
        source_header=lines[0].strip(),official_url=source['entry']['url']))

def slice_block(block,dates):
    index={d:i for i,d in enumerate(block['dates'])};assert all(d in index for d in dates)
    ids=np.array([index[d] for d in dates]);v=block['percent'][ids]
    assert np.isfinite(v).all() and not np.isin(v,[-99.99,-999.]).any()
    return v/100,dict(first_selected_source_line_1based=int(block['meta']['first_data_line_1based']+ids[0]),
                      last_selected_source_line_1based=int(block['meta']['first_data_line_1based']+ids[-1]),selected_T=len(ids),selected_missing=0)
