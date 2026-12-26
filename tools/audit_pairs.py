"""Audit local paired images in Parquet and optional paired ZIPs. Never download or train."""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import statistics
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from study_pairs import measure


def parquet_rows(path):
    import pyarrow.parquet as pq
    source = pq.ParquetFile(path)
    names = set(source.schema_arrow.names)
    alternatives = [('bw_image','color_image'),('conditioning_image','image'),('bw','color')]
    fields = next((pair for pair in alternatives if names.issuperset(pair)),None)
    if not fields:
        raise ValueError(f'Нет пары изображений в {path.name}.')
    def data(value):
        if isinstance(value,dict):
            value = value.get('bytes')
        if not isinstance(value,bytes) or not 0<len(value)<=48*1024**2:
            raise ValueError('Ожидаются встроенные изображения до 48 МБ.')
        return value
    for batch in source.iter_batches(batch_size=4,columns=list(fields),use_threads=False):
        for row in batch.to_pylist():
            yield tuple(data(row[name]) for name in fields)


def zip_rows(mono, color):
    def index(z):
        mapping = {}
        for entry in z.infolist():
            name = PurePosixPath(entry.filename.replace(chr(92),'/'))
            if ('__MACOSX' in name.parts or name.name.startswith('._') or entry.is_dir()
                    or name.suffix.lower() not in ('.png','.jpg','.jpeg','.webp')):
                continue
            if (name.is_absolute() or '..' in name.parts or ':' in str(name) or entry.flag_bits & 1
                    or entry.file_size>48*1024**2 or name.stem in mapping):
                raise ValueError('Неоднозначное имя, зашифрованный или слишком большой файл в ZIP.')
            mapping[name.stem] = entry
        if not mapping or len(mapping)>10000 or sum(i.file_size for i in mapping.values())>8*1024**3:
            raise ValueError('Ожидается ZIP с 1–10000 изображениями до 8 ГБ суммарно.')
        return mapping
    with zipfile.ZipFile(mono) as a,zipfile.ZipFile(color) as b:
        x,y = index(a),index(b)
        if x.keys()!=y.keys():
            raise ValueError('Имена в двух ZIP должны совпадать без расширения.')
        for name in sorted(x):
            yield a.read(x[name]),b.read(y[name])


def audit(sources):
    seen = Counter()
    groups = []
    for name,pairs in sources:
        rows = [measure(a,b) for a,b in pairs]
        if not rows:
            raise ValueError(f'Нет изображений в {name}.')
        seen.update((r['source'],r['target']) for r in rows)
        groups.append(dict(source=name,count=len(rows),near_gray=sum(r['mean_gray_delta']<2 for r in rows),
                           gray_mae=statistics.median(r['mean_gray_delta'] for r in rows),
                           edge_recall=statistics.median(r['edge_recall'] for r in rows),rows=rows))
    return dict(count=sum(seen.values()),unique=len(seen),groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet',type=Path,nargs='*')
    parser.add_argument('--zip',type=Path,nargs=2,action='append',default=[],metavar=('BW','COLOR'))
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    sources = [(p.name,parquet_rows(p)) for p in args.parquet]
    sources += [(a.name+' + '+b.name,zip_rows(a,b)) for a,b in args.zip]
    if not sources or args.output.exists():
        parser.error('Нужны входные файлы и новое имя отчёта.')
    result = audit(sources)
    with args.output.open('x',encoding='utf8') as fp:
        json.dump(result,fp,ensure_ascii=False,indent=2,allow_nan=False)
    print(f"Пар {result['count']} · Уникальных {result['unique']}")
    for group in result['groups']:
        print(group['source'],group['count'],group['near_gray'],group['gray_mae'],group['edge_recall'])


if __name__=='__main__':
    main()
