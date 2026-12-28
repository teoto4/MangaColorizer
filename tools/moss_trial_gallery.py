"""Build a self-contained offline album with reviewed originals and colour-only projections."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import re
from PIL import Image, ImageDraw, ImageFont
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local
from mip.cloth_book import ensure, child
from moss_trial_review import lookup, read, save


def html_data(doc):
    return json.dumps(doc, ensure_ascii=False, allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e')


def copy(ref, folder, name, size):
    origin = lookup(ref)
    with Image.open(origin) as im:
        ensure(list(im.size) == size and im.format == 'PNG', 'Mismatched PNG')
    out = child(folder, name)
    with origin.open('rb') as f, out.open('xb') as g:
        shutil.copyfileobj(f, g)
    ensure(digest(out) == ref['sha256'], 'Copy verification failed')
    return folder.name+'/'+name


def safe_id(s):
    ensure(re.fullmatch('[a-z][a-z0-9_]{0,40}',s) is not None, 'Invalid label')
    return s


def edits(folder, tag, expect):
    """Render the exact changed pixels on the scan, including the no-op case."""
    with Image.open(folder/'gray.png') as scan, Image.open(folder/'fan.png') as control, \
            Image.open(folder/(tag+'.png')) as candidate:
        grid = np.asarray(scan.convert('RGB')).copy()
        delta = np.any(np.asarray(control) != np.asarray(candidate), axis=2)
    ensure(int(delta.sum()) == expect, 'Changed pixel count mismatch')
    grid[delta] = [255, 91, 24]
    target = child(folder,tag+'-changes.png')
    with target.open('xb') as f:
        Image.fromarray(grid).save(f,format='PNG')
    return folder.name+'/'+target.name


def build(report, labels, output):
    findings = read(report)
    texts = read(labels)
    titles = texts['labels']
    ensure('gray' in titles and findings['pages'], 'Missing original label or pages')
    output.mkdir(exist_ok=False, parents=True)
    data = dict(pages=[], labels=titles, overview=texts['overview'])
    for k,page in findings['pages'].items():
        ensure('fan' in page['versions'], 'Missing 02.8 control')
        folder = child(output, safe_id(k))
        folder.mkdir(exist_ok=False)
        size = page['size']
        scan = copy(page['gray'],folder,'gray.png',size)
        modes = {'gray':dict(raw=scan, aligned=scan)}
        for tag,item in page['versions'].items():
            safe_id(tag)
            ensure(tag in titles and tag != 'gray', 'Missing title')
            raw = copy(item['raw_file'],folder,tag+'.png',size)
            aligned = copy(item['aligned'],folder,tag+'-y.png',size)
            stats = item['raw']
            modes[tag] = dict(raw=raw, aligned=aligned, stroke=stats['stroke_pct'],
                              c=stats['chroma'], low=stats['low_chroma_pct'],
                              y=stats['luma_error'], changed=item['changed'])
        for tag in ('local','strict'):
            if tag in modes and 'fan' in modes:
                modes[tag]['diff'] = edits(folder,tag,modes[tag]['changed'])
        description = texts['pages'][k]
        data['pages'].append(dict(key=k, size=size, modes=modes, edits=page.get('edits',[]), **description))
    data['source'] = digest(report)
    save(output/'catalog.json', data)
    markup = Path(__file__).with_name('moss_trial_gallery.html').read_text('utf8')
    ensure(markup.count('/*ALBUM*/') == 1, 'Invalid template')
    with (output/'index.html').open('x',encoding='utf8') as f:
        f.write(markup.replace('/*ALBUM*/',html_data(data)))
    return data


def comparison(directory, name, selections, tags, width=370, height=243):
    """Fixed windows are only for display. Cells in each row use identical source pixels."""
    data = read(directory/'catalog.json')
    pages = {p['key']:p for p in data['pages']}
    margin = 20
    step = width+10
    board = Image.new('RGB',(2*margin+len(tags)*step-10,74+len(selections)*(height+57)), '#111820')
    draw = ImageDraw.Draw(board)
    fonts = Path('C:/Windows/Fonts')
    label = ImageFont.truetype(str(fonts/'segoeuib.ttf'),20)
    small = ImageFont.truetype(str(fonts/'segoeui.ttf'),18)
    for i, (tag, title) in enumerate(tags):
        draw.text((margin+step*i,18),title,fill='#90e1c7' if tag=='fan' else '#edf1ff',font=label)
    for j,(key,box,caption) in enumerate(selections):
        line_y = 63+j*(height+57)
        page = pages[key]
        x,y,u,v = box
        ensure(0<=x<u<=page['size'][0] and 0<=y<v<=page['size'][1],'Window outside page')
        draw.text((margin,line_y),caption,fill='#cbd7e8',font=small)
        for i,(tag,_) in enumerate(tags):
            path = local(directory,Path(page['modes'][tag]['raw']))
            with Image.open(path) as im:
                crop = im.convert('RGB').crop(box)
            scale = min(width/crop.width,height/crop.height)
            cell = crop.resize((round(crop.width*scale),round(crop.height*scale)), Image.Resampling.LANCZOS)
            board.paste(cell,(margin+step*i+(width-cell.width)//2,line_y+33+(height-cell.height)//2))
    with child(directory,name+'.png').open('xb') as f:
        board.save(f,format='PNG')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('report',type=Path)
    cli.add_argument('labels',type=Path)
    cli.add_argument('output')
    args = cli.parse_args()
    build(local(ROOT/'Logs',args.report), local(ROOT/'Logs',args.labels), child(ROOT/'Result',args.output))
