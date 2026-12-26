"""Write a local, dependency-free panel comparison. No embedded user data in the repository."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

from PIL import Image

PAGE="""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src file: 'self'">
<title>Раскраска · Сравнение</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#11141b;color:#e4e6ed;font:15px/1.5 "Segoe UI",sans-serif;color-scheme:dark}
main{width:min(1540px,96%);margin:26px auto}h1{font-size:clamp(22px,3vw,34px);line-height:1.15;letter-spacing:-.7px;margin:6px 0}
h2{font-size:18px}p{margin:9px 0;color:#afb6c7}.tag,a{color:#8fddc4;text-decoration:none}.tag{letter-spacing:1.6px;font-size:12px;font-weight:650}
.line{display:flex;gap:12px;flex-wrap:wrap;align-items:end}label{color:#bcc4d4;font-size:13px;display:grid;gap:5px}
select,button,.action{font:inherit;color:#f9f9ff;background:#262b37;border:1px solid #3c4656;padding:8px 13px;border-radius:8px;cursor:pointer}
select{font-size:15px;max-width:90vw;min-height:42px}
button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid #a1e2d0}
button:hover,.action:hover{background:#364152}.primary{background:#89dec1;color:#0c2022;font-weight:600}.primary:hover{background:#aeffe4}
#controls{margin:18px 0;padding:16px;background:#1a1e28;border:1px solid #2c3240;border-radius:12px}
#window{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.picture{position:relative;overflow:hidden;border-radius:5px;background:#06080c}
.picture img{position:absolute;height:auto;display:block;max-width:none;user-select:none}.picture .top{clip-path:inset(0 0 0 var(--split))}
.splitter{position:absolute;inset:0 auto 0 50%;width:2px;background:#80e9c5;pointer-events:none}
#range{width:100%;margin:12px 0;accent-color:#80e9c5}
.head{display:flex;gap:10px;justify-content:space-between;font-size:14px;padding-bottom:8px;align-items:center}
#window.single{display:block;max-width:1050px;margin:auto}.muted{color:#8993a5}
#note{margin:12px 0;padding-left:13px;border-left:3px solid #8fddc4;color:#d4d9e7}
details{margin-top:20px;border:1px solid #373e4c;background:#1b2029;border-radius:10px;padding:14px;overflow:auto}
summary{cursor:pointer;color:#a6e2d2;font-size:17px}
table{width:100%;text-align:right;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;margin-top:12px}
td,th{padding:9px;border-bottom:1px solid #373e4c}th{font-weight:500;color:#bdc4d2}td:first-child,th:first-child{text-align:left}
#strip{display:flex;gap:8px;overflow:auto;align-items:center;margin:15px 0}#strip button{padding:4px;line-height:1;font-size:13px}
#strip img{height:92px;width:66px;display:block;object-fit:contain;margin-bottom:6px}
#strip .picked{border-color:#95e6ce;color:#95e6ce}
@media(max-width:740px){#window{grid-template-columns:1fr}#controls{padding:10px}.line{gap:7px}main{margin:14px auto}}
</style></head>
<body><main><div class="tag">MANGA INTELLIGENCE · COLORIZATION ENGINE 2.0</div>
<h1>Проверка раскраски</h1>
<p id="intro"></p>
<div id="controls"><div class="line">
<label>Страница<select id="page"></select></label><label>Фрагмент<select id="part"></select></label>
<label>Слева<select id="left"></select></label><label>Справа<select id="right"></select></label>
<button id="swap" title="Поменять стороны">⇄</button><button class="primary" id="toggle">Наложить</button>
</div></div><div id="note"></div>
<div id="strip"></div><input hidden type="range" min="0" max="100" value="50" id="range" aria-label="Граница сравнения">
<div id="window"></div>
<details open><summary>Результаты по выборке</summary><div id="score"></div>
<p>Ближе к 1 означает лучшее совпадение контуров. Для остальных столбцов меньше значит лучше. Величина ошибки цвета — расстояние в координатах a и b пространства Lab до заданного оттенка. Яркость в этот показатель не входит. Разброс сравнивает одних и тех же героев и материалы при одинаковом свете.</p>
<p>Детали измерены по разнице лапласианов яркости. Текст — среднее отклонение яркости в размеченных фрагментах. Это проверка сохранности штрихов, она не оценивает смысл текста. У ColorUNet показан быстрый вывод с защитой линий без общей обработки главы.</p>
</details><p>Все файлы открываются с этого компьютера. Чтобы увидеть изображение в натуральную величину, нажмите на название варианта. Стрелки влево и вправо переключают страницы. Некоторые сцены предназначены для взрослых.</p>
</main><script>
const data=DATA_HERE;
const $=s=>document.getElementById(s), page=$('page'),part=$('part'),left=$('left'),right=$('right'),win=$('window'),slider=$('range');
const names={source:'Оригинал',start:'Start 2.2',precise:'Precise',artistic:'Artistic',unet:'ColorUNet','no-second':'Precise без второй модели'};
const el=(p,n,t,c)=>{let a=document.createElement(n);if(t)a.textContent=t;if(c)a.className=c;p.append(a);return a};
const label=k=>names[k]||k,fmt=n=>n==null?'—':Number(n).toLocaleString('ru-RU',{maximumFractionDigits:5});
const options=(node,list)=>{node.replaceChildren(); for(const [key,name] of list)node.add(new Option(name,key))};
const view=()=>data.cases[+page.value],panel=()=>view().regions[+part.value];
let overlay=false;
options(page,data.cases.map((p,i)=>[i,p.name]));
for(let s of [left,right])options(s,Object.keys(data.cases[0].images).map(k=>[k,label(k)]));
left.value='start';right.value='precise';
$('intro').textContent=data.summary.all.start.pages+' страниц · '+data.summary.all.start.panels+' панелей · '+data.summary.all.start.objects+' мелких деталей · '+data.summary.all.start.colors+' цветовых проб';
function clip(div,key,top){
 const p=view(), [x,y,r,b]=panel().rect;
 div.style.aspectRatio=(r-x)+' / '+(b-y);
 const a=el(div,'img');a.src=p.images[key];a.alt=label(key)+' — '+p.name;
 Object.assign(a.style,{left:(-100*x/(r-x))+'%',top:(-100*y/(b-y))+'%',width:(100*p.size[0]/(r-x))+'%'});
 if(top){let marker=(x+(r-x)*(+slider.value/100))/p.size[0]*100;a.style.clipPath='inset(0 0 0 '+marker+'%)'}
}
function change(){
 const box=win.querySelector('.splitter');if(!box)return;
 const [x,y,r,b]=panel().rect;box.style.left=slider.value+'%';
 box.previousElementSibling.style.clipPath='inset(0 0 0 '+(x+(r-x)*(+slider.value/100))/view().size[0]*100+'%)'
}
function render(){
 win.replaceChildren();win.className=overlay?'single':'';
 slider.hidden=!overlay;$('toggle').textContent=overlay?'Рядом':'Наложить';
 const p=view(), a=left.value,b=right.value;
 const link=(bar,key)=>{let n=el(bar,'a',label(key)+' ↗');n.href=p.images[key];n.target='_blank';n.rel='noopener'};
 for(let key of overlay?[a]:[a,b]){
   const card=el(win,'section'),bar=el(card,'div',null,'head');
   link(bar,key);
   if(overlay)link(bar,b);else el(bar,'span',panel().name,'muted');
   const d=el(card,'div',null,'picture');clip(d,key,false);
   if(overlay){clip(d,b,true);el(d,'div',null,'splitter');change()}
 }
 $('note').textContent=(p.set==='dev'?'Настройка. ':'Отложенная проверка. ')+p.note;
}
function choose(){
 options(part,view().regions.map((r,i)=>[i,r.name]));part.value='0';
 [...$('strip').children].forEach((a,i)=>a.className=i===+page.value?'picked':'');render()
}
for(const [i,p] of data.cases.entries()){
 const b=el($('strip'),'button');const im=el(b,'img');im.loading='lazy';im.src=p.images.source;im.alt=p.name;
 el(b,'span',p.short);b.onclick=()=>{page.value=i;choose()}
}
page.onchange=choose;part.onchange=left.onchange=right.onchange=render;
$('toggle').onclick=()=>{overlay=!overlay;render()};slider.oninput=change;
$('swap').onclick=()=>{const v=left.value;left.value=right.value;right.value=v;render()};
document.addEventListener('keydown',e=>{if(['SELECT','INPUT','BUTTON'].includes(e.target.tagName)||!['ArrowLeft','ArrowRight'].includes(e.key))return;
 page.value=(+page.value+data.cases.length+(e.key==='ArrowRight'?1:-1))%data.cases.length;choose()});
for(const [split,modes] of Object.entries(data.summary)){
 const p=$('score');el(p,'h2',({all:'Весь набор',held:'Отложенная проверка',dev:'Настройка'}[split]||split)+' · '+modes.start.panels+' панелей');
 const t=el(p,'table'),head=el(t,'tr');
 for(let s of ['Метод','Контуры ↑','Яркость','Детали','Текст','Цвет','Разброс','Мелкие детали','Ошибки туши'])el(head,'th',s);
 for(const [k,m] of Object.entries(modes)){
   const r=el(t,'tr');el(r,'td',label(k));for(let f of ['geometry','luma','detail','text','distance','scatter','object_detail','ink'])el(r,'td',fmt(m[f]));
 }
}
page.value=data.initial;choose();
</script></body></html>"""


def write(manifest,report,dest,notes=None,initial=0):
    data=dict(cases=[],summary=report['summary'],initial=initial)
    for case in manifest['cases']:
        src=Path(case['source'])
        with Image.open(src) as f:
            w,h=f.size
        parts=[dict(name='Вся страница',rect=[0,0,w,h])]
        parts+=[dict(name=f'Кадр {i+1}',rect=r) for i,r in enumerate(case['panels'])]
        parts+=[dict(name=f"Деталь {i+1} · {r['name']}",rect=r['rect']) for i,r in enumerate(case.get('objects',[]))]
        uris={}
        for key,image in dict(source=str(src),**case['renders']).items():
            path=Path(image).resolve(strict=True)
            try:
                uris[key]=quote(Path(os.path.relpath(path,dest.parent)).as_posix(),safe='/')
            except ValueError:
                uris[key]=path.as_uri()
        data['cases'].append(dict(name=src.parent.name+' / '+src.stem,short=src.stem,images=uris,
                                  size=[w,h],regions=parts,set=case['set'],note=(notes or {}).get(case['id'],'')))
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    dest.write_text(PAGE.replace('DATA_HERE',encoded),encoding='utf8')


if __name__=='__main__':
    manifest,report,dest=map(Path,sys.argv[1:])
    write(json.loads(manifest.read_text('utf-8-sig')),json.loads(report.read_text('utf8')),dest)
