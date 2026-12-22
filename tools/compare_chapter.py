"""Write a self-contained comparison viewer beside local Result folders."""
from pathlib import Path
import sys
import os
import json
from urllib.parse import quote
import argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import audit_chapter
HTML="""<!doctype html>
<html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>Сравнение главы · MangaColorizer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#191c20;color:#f6f7fa;font:15px system-ui}
main{max-width:1450px;margin:auto;padding:16px}
header,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{font-size:21px;margin:0 auto 0 0}button,select{background:#272c32;color:#fff;border:1px solid #474f58;border-radius:7px;padding:8px;font:inherit}
button:hover,select:hover{border-color:#86d3b6}button:disabled{opacity:.35}button{cursor:pointer}
output{color:#92d8c6}input{flex:1;accent-color:#77dabc;min-width:100px}
p{margin:9px 0;color:#bdc5cc;font-size:14px}
#stage{margin:10px auto;position:relative;width:fit-content;background:#212529}
img{display:block;max-height:73vh;max-width:100%;user-select:none;pointer-events:none}
#over{position:absolute;inset:0;width:100%;height:100%;clip-path:inset(0 50% 0 0)}
#rule{position:absolute;top:0;bottom:0;left:50%;border-left:2px solid #64ebc4}
#stage{cursor:ew-resize;touch-action:pan-y}
.large img{max-height:none;max-width:none}.large{overflow:auto}
details{margin-top:16px;color:#bdc5cc}summary{cursor:pointer}
</style>
<main><header><h1>Сравнение главы</h1>
<button id="prev" aria-label="Назад">←</button><select id="pages" aria-label="Страница"></select>
<button id="next" aria-label="Вперёд">→</button><button id="zoom">Масштаб 100%</button></header>
<p id="info"></p>
<div class="row"><select id="left" aria-label="Слева"><option value="before">Слева · До проверки</option>
<option value="source">Слева · Оригинал</option></select>
<input type="range" min="0" max="100" step="0.1" value="50" aria-label="Граница сравнения" id="slider">
<output>Справа · После проверки</output></div>
<div id="tray"><div id="stage"><img id="under" alt="После проверки"><img id="over" alt="До проверки"><div id="rule"></div></div></div>
<p>Перетащите линию по странице. Стрелки на клавиатуре переключают страницы, пока фокус вне списка или ползунка.</p>
<details><summary>Как читать сравнение</summary>
<p>Оба варианта используют один и тот же черновик. В правой версии заново проверены герои, материалы и свет с учётом сохранённых ответов. Изменённые пиксели показывают объём правки. Их количество не определяет качество.</p>
<p>Изображения открываются с диска. Сохраняйте расположение папок Input и Result относительно этого файла.</p></details></main>
<script>
const rows=__ROWS__, q=id=>document.getElementById(id)
const pages=q('pages'),slider=q('slider'),stage=q('stage')
rows.forEach((v,i)=>pages.add(new Option((i+1)+' / '+rows.length+' · '+v.name,i)))
function show(i){
 i=Math.min(rows.length-1,Math.max(0,i))
 pages.selectedIndex=i
 const r=rows[i]
 q('prev').disabled=!i
 q('next').disabled=i===rows.length-1
 q('under').src=r.after
 q('over').src=r[q('left').value]
 q('info').textContent=(r.count?'Изменено пикселей · '+r.count.toLocaleString('ru'):'Версии совпадают')+'   ·   Защищённые пиксели совпали с оригиналом'+(r.scene?'   ·   '+r.scene:'')
}
q('prev').onclick=()=>show(pages.selectedIndex-1)
q('next').onclick=()=>show(pages.selectedIndex+1)
pages.onchange=q('left').onchange=()=>show(pages.selectedIndex)
q('zoom').onclick=()=>{q('zoom').textContent=q('tray').classList.toggle('large')?'Вписать':'Масштаб 100%'}
slider.oninput=()=>{
 q('rule').style.left=slider.value+'%'
 q('over').style.clipPath='inset(0 '+(100-slider.value)+'% 0 0)'
}
function drag(e){
 const b=stage.getBoundingClientRect()
 slider.value=100*(e.clientX-b.left)/b.width
 slider.oninput()
}
stage.onpointerdown=e=>{stage.setPointerCapture(e.pointerId);drag(e)}
stage.onpointermove=e=>{if(stage.hasPointerCapture(e.pointerId))drag(e)}
onkeydown=e=>{
 if(['INPUT','SELECT'].includes(document.activeElement.tagName))return
 if(e.key==='ArrowLeft')show(pages.selectedIndex-1)
 if(e.key==='ArrowRight')show(pages.selectedIndex+1)
}
show(0)
</script></html>"""


def render(before,after,output):
    rows=[]
    def relative(path):
        actual=Path(path).resolve()
        if not any(actual.is_relative_to((ROOT/key).resolve()) for key in ('Input','Result')):
            raise ValueError('Ожидался файл из Input или Result')
        return quote(Path(os.path.relpath(actual,output.parent)).as_posix())
    for row in audit_chapter.audit(after,before):
        def job(log):return json.loads((log/str(row['page'])/'run.json').read_text('utf8'))
        a,b=job(before),job(after)
        if a['draft_hash']!=b['draft_hash']:raise ValueError('Для сравнения нужны одинаковые черновики')
        reasons=b['chapter'].get('lighting',[])
        scene='Зоны света · '+str(len(reasons)) if reasons else ''
        rows.append(dict(name=row['source'],count=row['changed'],scene=scene,source=relative(a['source']),
                         before=relative(a['output']),after=relative(b['output'])))
    if output.suffix.lower()!='.html':raise ValueError('Нужно имя файла .html')
    with output.open('x',encoding='utf8') as file:
        file.write(HTML.replace('__ROWS__',json.dumps(rows,ensure_ascii=False).replace('<',r'\u003c')))
    print(len(rows),output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    render(args.before,args.after,args.output)
