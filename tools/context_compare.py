"""Build a local, offline A/B viewer. All input paths are relative to the manifest."""
import argparse
import json
from pathlib import Path
from urllib.parse import quote


def build(manifest, dest):
    root = manifest.parent.resolve()
    data = json.loads(manifest.read_text('utf-8-sig'))
    if not data:
        raise ValueError('No pages')
    for item in data:
        for key in ('original','precise','context','mask'):
            if not item.get('images',{}).get(key):
                raise ValueError('Missing '+key)
        for key,path in item['images'].items():
            file = (root/path).resolve(strict=True)
            if file.suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):
                raise ValueError('Expected a local image')
            item['images'][key] = quote(file.relative_to(dest.parent.resolve()).as_posix())
    template = Path(__file__).with_suffix('.html').read_text('utf8')
    pages = json.dumps(data,ensure_ascii=False).replace('<',r'\u003c')
    with dest.open('x',encoding='utf8') as fp:
        fp.write(template.replace('/*LOCAL_PAGES*/[]',pages))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    build(args.manifest,args.dest)
