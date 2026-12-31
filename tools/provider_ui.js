// Both online views start on Codex. Changing the route never submits work.
function setupProvider(fix,onChange) {
 const select=document.getElementById('provider')
 const status=document.getElementById('providerStatus')
 const note=document.getElementById('privacy')
 const names={codex:'Codex',grok:'Grok Build',local:'Qwen3.5 9B'}
 let ready
 function paintProvider(){
  const id=select.value
  status.textContent=!ready?'Проверяю доступ…':ready[id]?(id==='local'?'Файлы на ПК':'Вход подтверждён'):
    id==='codex'?(ready.message||'Проверьте вход в Codex'):
    id==='grok'?'Нужен вход через Grok-Login.cmd':'Проверьте файлы Qwen'
  status.style.color=ready&&!ready[id]?'#ffb48e':''
  note.textContent=id==='local'?'Анализ и обработка на этом ПК. Для работы без интернета.':
    (fix?'По кнопке ниже в '+names[id]+' уйдут запрос, страница, доступный скан, до двух соседних страниц и выдержка из памяти книги.':
         'При новой раскраске в '+names[id]+' уйдут выбранные сканы и выдержка из памяти книги. Проверь режим контроля ниже.')
  if(!fix&&id==='grok')note.textContent+=' Для листов с крупной сценой и маленькой широкой вставкой возможен отдельный запрос со сканом и его фрагментами для сверки обстановки.'
  if(fix)document.getElementById('go').textContent='Показать правку · '+names[id]
 }
 select.onchange=()=>{paintProvider();onChange()}
 paintProvider()
 api('provider').then(s=>{ready=s;paintProvider()}).catch(()=>{ready={};paintProvider()})
}
