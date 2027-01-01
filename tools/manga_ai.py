"""One prompt, validation and output vocabulary. No automatic failover."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from functools import lru_cache

from PIL import Image
import grok_transport
import solace
from mip.runtime import local_gpu_job

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'codex':'Codex', 'grok':'Grok Build', 'local':'Qwen3.5 9B'}
HIDE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
VERSION = 'manga-ai/1'
GEOMETRY = 'native-scan/1'
MAX_IMAGES = 4
BOOK_EVIDENCE = (
    'Источники сведений о героях. Не ищи персонажей в интернете, по картинке или во внешних '
    'справочниках. Используй сами страницы, реплики, обложку, память этой книги и явно '
    'предоставленные для неё материалы. Не переноси из других произведений личность, биографию '
    'или цвета по сходству внешности или имени. При сомнении сохрани временный ID и укажи '
    'неопределённость. Внешний референс не требуется. Выбранный по рисунку цвет обозначь '
    'как предположение и сохраняй за этим героем.'
)


class Unavailable(ValueError):
    """Transport failure, distinct from an unsafe, refused or ambiguous task."""


class AnalysisRefused(ValueError):
    """An explicit refusal is final for this request, not a transport failure."""


class AnalysisUncertain(ValueError):
    """The provider cannot complete a reading without user input."""


def settings():
    cfg = json.loads((ROOT/'Config/manga-ai.json').read_bytes())
    cfg.pop('image_long_side',None)  # Legacy local profiles cannot re-enable resizing.
    limits = dict(timeout_seconds=(30,900),overview_group=(2,12),
                  recent_pages=(1,8),local_seed=(0,2**31-1),local_context=(8192,65536),
                  local_max_tokens=(512,8192))
    if (cfg.get('version') != VERSION or cfg.get('codex_effort') not in ('low','medium','high','xhigh')
            or any(type(cfg.get(k)) is not int or not a<=cfg[k]<=b for k,(a,b) in limits.items())):
        raise ValueError('Проверьте Config/manga-ai.json.')
    return cfg


def rules():
    guide = (ROOT/'STORY_ASSISTANT.md').read_text('utf-8')
    # The wire schema replaces the hand-authored JSON example, never the material rules.
    return ('\n'.join(((ROOT/'AI_RULES.md').read_text('utf-8'),BOOK_EVIDENCE,
                       guide.split('## Как заполнить локальный черновик')[0])))


def check_provider(name):
    if not isinstance(name,str) or name not in LABELS:
        raise ValueError('Выберите Codex, Grok Build или локальный Qwen.')
    return name


def environment():
    # Keep the CLI login. Do not inherit API billing, endpoints, or a parent app session.
    return {k:v for k,v in os.environ.items()
            if k.upper()=='CODEX_HOME' or not k.upper().startswith(
                ('OPENAI_', 'CODEX_', 'AZURE_OPENAI_', 'XAI_', 'GROK_'))}


@lru_cache(maxsize=1)
def _executable():
    if os.name=='nt':
        # Desktop shortcuts run without the PATH additions made by Codex itself.
        shell = Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
        try:
            proc = subprocess.run([str(shell),'-NoProfile','-NonInteractive','-Command',
                '[Console]::OutputEncoding=[Text.Encoding]::UTF8;'
                '(Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1).InstallLocation'],
                capture_output=True, timeout=14, creationflags=HIDE)
            root = Path(proc.stdout.decode('utf-8-sig').strip())
            exe = root/'app/resources/codex.exe'
            if root.is_absolute() and exe.is_file():
                return exe
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            pass
    for folder in os.get_exec_path():
        path = Path(folder)
        if path.is_absolute() and path.resolve()!=Path.cwd().resolve():
            exe = path/('codex.exe' if os.name=='nt' else 'codex')
            if exe.is_file() and os.access(exe,os.X_OK):
                return exe
    raise Unavailable('Не найден Codex. Откройте приложение Codex и войдите через ChatGPT.')


def codex_exe():
    exe = _executable()
    if not exe.is_file():
        _executable.cache_clear()
        exe = _executable()
    return exe


def login():
    exe = codex_exe()
    try:
        p = subprocess.run([str(exe),'login','status'],capture_output=True, timeout=15,
                           cwd=exe.parent,env=environment(),creationflags=HIDE)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unavailable('Codex не ответил при проверке входа.') from e
    if p.returncode or b'logged in using chatgpt' not in (p.stdout+p.stderr).lower():
        raise Unavailable('Нужен вход в Codex через ChatGPT. Ключ API не используется.')
    return exe


def local_paths():
    profile=json.loads((ROOT/'Config/cast-judge.json').read_bytes())
    return tuple(ROOT/'models/cast-judge'/profile[k]['name'] for k in ('model','vision'))


def status():
    grok = grok_transport.authenticated()
    try:
        local = all(p.is_file() for p in (ROOT/'engine/vision/llama-mtmd-cli.exe',*local_paths()))
    except (OSError,ValueError,TypeError,KeyError):
        local = False
    try:
        login()
    except Unavailable as e:
        return dict(codex=False,grok=grok,local=local,message=str(e))
    return dict(codex=True,grok=grok,local=local,message='Вход через ChatGPT подтверждён. Доступность проверится при запросе.')


def obj(**props):
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)


def many(member):
    return dict(type='array',items=member)


def enum(*choices):
    return dict(type='string',enum=list(choices))


S = dict(type='string')
N = dict(type='integer')
STATUS = enum('ok','uncertain','refused')
SURFACE_V2 = obj(owner=S, part=S, kind=enum('body','garment','prop','fluid','intimate'),
              tone=S, state=enum('visible','partial','worn','raised','lowered','pulled_aside',
                              'detached','removed','occluded','unknown','offscreen'),
              zone=enum('upper','lower','both','accessory',''), bare=enum('','upper','lower','both'),
              at=S, evidence=S, change=S, return_basis=enum('','story','visual'), cover=S)
FRAME_V2 = obj(where=S,timeline=S,action=S,location=S,place_evidence=S,fixtures=many(S),objects=many(SURFACE_V2))
ARCHIVE_PAGE = obj(status=STATUS,reason=S,synopsis=S,scene=S,frames=many(FRAME_V2),uncertain=S)
NAME_READING = obj(owner=S,name=S,panel=N,quote=S,evidence=S)
PAGE_V2 = obj(status=STATUS,reason=S,names=many(NAME_READING),event=S,
              synopsis=S,scene=S,frames=many(FRAME_V2),uncertain=S)
# Preserve the archived formats. RGB is a separate, checked value, never parsed from prose.
SURFACE_V3 = obj(**SURFACE_V2['properties'],focus=enum('action','lead','contact','setting','detail',''))
FRAME_V3 = obj(**dict(FRAME_V2['properties'],objects=many(SURFACE_V3)))
PAGE_V3 = obj(**dict(PAGE_V2['properties'],frames=many(FRAME_V3)))
SURFACE = obj(**SURFACE_V3['properties'],rgb=S)
FRAME = obj(**dict(FRAME_V2['properties'],objects=many(SURFACE)))
SCHEMAS = {
    'shorten':obj(status=STATUS,reason=S,addresses=many(obj(panel=N,owner=S,part=S,kind=S,at=S))),
    'overview':obj(status=STATUS,reason=S,summary=S,
                   cast=many(obj(owner=S,traits=S,colors=S)), continuity=S),
    'page':obj(status=STATUS,reason=S,names=many(NAME_READING),event=S,
               synopsis=S,scene=S,frames=many(FRAME),uncertain=S),
    'fix':obj(status=STATUS,reason=S,owner=S,part=S,kind=enum('skin','clothing','hair','metal','object'),
              color=S,point_2d=many(N),bbox_2d=many(N),evidence=S)
}
PALETTE_POLICY = ('Твоя цель — выразительная естественная цветная иллюстрация. Если цвет не задан, '
                  'сам выбери гармоничную палитру по сюжету и форме. Бери выразительные оттенки и '
                  'читаемый контраст тёплого с холодным. Серый тон скана показывает светлоту. '
                  'Серые цвета оставляй только там, где их подсказывает материал или сюжет. '
                  'Сохраняй свой выбор на всех повторных появлениях, включая воспоминания. '
                  'В обзоре опиши видимые предметы и события, если нет людей, cast=[]. '
                  'На отдельном листе сам выбери правдоподобные оттенки и оставь cover пустым. '
                  'Отсутствие подтверждённого цвета ожидаемо. При понятной сцене ставь ok, а '
                  'неуверенность в мелочи опиши отдельно. При реальной неоднозначности задачи '
                  'остановись с uncertain. При отказе верни refused. ')
READING = (
    'Читай лист как продолжение одной книги. До пересказа сопоставь действующих лиц с '
    'memory.people и событиями memory.events, прочти реплики первого скана по порядку. '
    'Английский owner — постоянный ключ палитры. Русское имя для читателя хранится отдельно. '
    'При первом упоминании знакомого героя в synopsis и event употребляй известное имя, '
    'даже если в этом кадре его не произносят. Сохрани прежний owner после знакомства. '
    'Если имени нет, используй устойчивую роль. Не заменяй имя описанием внешности. '
    'В names дай только названных на ЭТОМ скане персонажей, которых удалось связать с рисунком. '
    'name — имя по-русски в именительном падеже, panel — номер кадра с текстом от 1, '
    'quote — короткая дословная часть видимой реплики с именем, evidence — по чему понятно, '
    'кого назвали. Различай говорящего, адресата, упомянутого человека и голос в телефоне. '
    'Не считай догадку, соседний скан или запись памяти новым свидетельством. '
    'Нет прямых оснований — names=[]. Для спорных имён из memory.name_conflicts укажи '
    'неопределённость. В event одной фразой до 180 знаков укажи, что произошло или изменилось, '
    'где и с кем. В synopsis объясни продолжение либо смену сцены по репликам и рисунку. '
    'Первый обзор по сканам предварителен. Подробные наблюдения страниц важнее него. '
    'Если продолжается разговор, восстанови, кто к кому обращается, что каждый видит и слышит. '
    'Различай реальное действие в кадре и то, что герой рассказывает о нём собеседнику. '
    'Не переставляй местами того, кто задал вопрос, и того, кто на него отвечает. '
    'Не выдавай будущие события за уже случившиеся. Рамка вставки сама по себе не экран. ')
REVIEW_NAMES = (
    'Для узнавания действующих лиц сверь memory.people, memory.events и видимые приметы. '
    'Источник имени может быть на более позднем листе. Это не меняет момент действия, '
    'одежду и свет исходного кадра. Не объединяй владельцев из memory.name_conflicts '
    'по одному имени. Сохрани ключи палитры owner. ')
PAGE_FOCUS = (
    'Сначала определи главное видимое событие и его участников. Сохрани в scene короткую '
    'английскую фразу с субъектом, глаголом и объектом действия. Для нескольких ключевых '
    'действий привяжи их к разным кадрам. Не добавляй в неё предположения и скрытые предметы. '
    'Сверь по порядку последний известный момент этой сцены, текущий скан и доступный '
    'следующий скан. Следующий ракурс помогает распознать предмет, но не переносит назад '
    'позу, надетую вещь, след или событие. Если герой вернулся после перерыва, проверь '
    'его прежний ID, последнее появление и временную линию. Не переноси выводы '
    'из предварительной сводки вопреки подробному рисунку и репликам. '
    'Перед заполнением objects сверь участников с memory.people и memory.base_tones. '
    'Называй каждого знакомого владельца, деталь и вид материала точно как в памяти. '
    'Для каждой видимой записи назначь один focus по её роли на этом листе. При пересечении '
    'выбирай первую подходящую роль. action — без этой детали нельзя понять действие, '
    'его результат или границу контакта. Сюда же относятся видимые интимные участки взрослых, '
    'связанные с ними крепления, места контакта и распознанные выделения. lead — опорные '
    'приметы главных героев листа и их одежда. У каждого героя выдели хотя бы одну видимую '
    'опору action или lead. contact — остальные сложные стыки, части тела и взаимодействия. '
    'setting — окружение и второстепенные персонажи. detail — второстепенные мелочи. '
    'Для скрытого или неизвестного объекта focus="". Важность определяется действием, '
    'даже если предмет занимает несколько пикселей. Для action в at дай различающую '
    'привязку к границе, для необычной формы сохрани и её отличительный признак. '
    'Проверь, что у каждого показанного результата действия есть объект, адрес и цвет. '
    'Для уже распознанного вещества сверяй memory.substance_tones только при совпадении '
    'владельца, материала и timeline. Прошлая запись не доказывает наличие следа сейчас. ')
TASKS = {
    'shorten':(
        'В проверенном плане не хватило места для всех обязательных адресов. '
        'Верни только сокращения at из addresses. Сверяй с первым сканом. '
        'Для каждой изменённой записи дословно повтори panel, owner, part, kind. '
        'В at вычеркни повторы и лишние слова. Не вводи новых слов. Сохрани '
        'сторону, форму, отличительную кромку, крепление и расположение относительно '
        'соседней поверхности. Не меняй порядок слов. Если безопасно сократить нельзя, '
        'пропусти запись. Отсутствие сокращений при ясной задаче означает ok и addresses=[].'),
    'overview': PALETTE_POLICY+'Читай отдельные сканы по номерам в order. Список images указывает роль '
                'каждого вложения. Восстановленная копия идёт сразу после соответствующего исходника. '
                'Считай каждую страницу один раз. Дай связное резюме на русском, устойчивые английские имена '
                'и признаки героев, видимые образцы цвета, переходы и неопределённости. Без додумывания. '
                'Для схемы сократи summary до 1600 символов, continuity до 900, traits и colors до 200 каждый. '
                'Граница подборки сканов не означает смену главы или действующих лиц. '
                'Сверь продолжение действия с previous, а при возвращении к ранним сценам проверь '
                'также earlier. Для знакомого героя сохрани его ключ при смене ракурса и одежды. '
                'При совпадении одного только имени или цвета оставь связь под вопросом. '
                'Если есть memory, сверяй видимые приметы и сохраняй ключи уже опознанных героев. '
                'Подробный разбор отдельных изображений идёт следующим шагом.',
    'page': READING+PAGE_FOCUS+PALETTE_POLICY+'Первая картинка — нужный исходный лист. Остальные — только контекст. Верни короткий русский '
            'пересказ synopsis, одно короткое английское предложение scene. Дай все frames в порядке чтения. '
            'where — короткая английская позиция. timeline — стабильный ключ времени. action и evidence — '
            'по-русски. Укажи видимые материалы и границы. Один owner и part на объект в панели. '
            'owner = постоянное короткое английское имя или scene. part = короткое английское название, '
            'tone = неизменный базовый цвет по-английски. rgb = ровно один цвет #RRGGBB в sRGB '
            'для каждого видимого материала, включая частично видимый. Для скрытого оставь rgb пустым. '
            'При совпадении владельца и материала повтори rgb из памяти. Если у старой записи есть '
            'только tone, подбери к нему один код по подходящему цветному образцу или по смыслу. '
            'Для прозрачного материала укажи тон блика, прозрачность сохрани в at. '
            'Свет и тень не меняют базовый код. at = короткий точный адрес по-английски с кромкой и формой. '
            'Сохрани диалоги и причины в русском разборе. В scene и at не цитируй реплики. '
            'В этих полях не повторяй цвета, имена владельцев и названия вещей без нужды. '
            'Одежда требует zone и состояния worn, raised, lowered, pulled_aside либо detached. Для прочих '
            'видимых объектов state=visible или partial и zone="". Непустой bare допустим только '
            'у видимого kind=body с конкретным владельцем при явно открытой всей зоне. Для '
            'intimate, prop, garment, fluid и для scene оставляй bare="". '
            'После возврата одежды нужны change и return_basis. cover содержит основание из видимой цветной '
            'обложки или "". Необязательные строки заполняй "". Не теряй маленькие панели. Сохрани '
            'краткость английских фраз. Лимит MOSS относится только к итоговой команде. '
            'Не выбрасывай из frames и objects видимые материалы ради этого лимита. '
            'Оставь подробные объяснения в action и evidence. Для новых ключей выбирай короткие '
            'различимые слова. В первом ответе делай where и at короткими, без повторов. '
            'Сохрани действие, границы, владельцев, их ключи, состояния и конкретные оттенки. '
            'Не добавляй неподтверждённые предметы ради количества. '
            'Повторяй точные owner и part из cast и memory. Для частей одного героя используй '
            'стабильные ключи skin, hair, eyes. Разные костюмы получают разные part. '
            'В memory.outfit_examples даны приметы ранее видимых вещей. Ищи совпадение кромок, '
            'шнуровки и формы. Назови даже небольшой видимый лоскут, если он узнаваем. '
            'Пример из прошлого кадра сам по себе не доказывает наличие одежды сейчас. '
            'Для одной вещи во всех кадрах указывай zone по всей вещи, а не только по попавшей '
            'в кадр части. Различай одноимённые детали на разных участках одежды. '
            'В каждом кадре location — устойчивый короткий английский ключ конкретного места '
            'из memory.locations или новый отличительный ключ. В place_evidence укажи по-русски '
            'видимый ориентир или прямую связь с предыдущим кадром. Одного сходства недостаточно. '
            'fixtures — список только точных part неподвижных деталей места из объектов этого кадра '
            'с owner=scene и kind=prop, например стена или пол. Предмет в руках, свет, жидкость и '
            'временные декорации не закрепляй. При сомнении location="", place_evidence="", fixtures=[]. '
            'Смена света не меняет базовый цвет. При переходе в другое помещение смени ключ. '
            'Наличие открытой кожи рядом с тканью не означает bare всей зоны. Если в одной области '
            'есть и открытая кожа, и надетая одежда, оставь bare пустым и опиши кромку в at. '
            'Для видимых взрослых персонажей сверь каждый видимый анатомический фрагмент '
            'и каждое вещество в action с отдельной записью objects. Прямо назови то, что подтверждено '
            'репликами и рисунком. Укажи цвет и положение видимого фрагмента, даже рядом с полосой. '
            'Слова discharge, moisture и fluid допустимы только при неизвестном составе. '
            'На каждом ракурсе отделяй материал поверхности от прикреплённой к ней мелкой детали.',
    'fix': REVIEW_NAMES+'Исправь одну деталь по жалобе. Первая картинка — текущая версия. Другие картинки и сводка — '
           'только ориентиры. Предложи объект именно на первой картинке. Учитывай клик даже при наличии '
           'словесного ориентира. Клик указывает часть объекта, не цвет. Определи владельца, материал и '
           'желаемый базовый полутон из запроса, палитры и соседних видимых областей. Сохраняй свет и тени. '
           'owner и part — английские ключи. color — #RRGGBB. point_2d = [x,y] внутри объекта, '
           'bbox_2d = [left,top,right,bottom] вокруг одной видимой детали. Все координаты целые от 0 '
           'до 1000 относительно всей первой картинки, начало сверху слева. reason и evidence — коротко '
           'по-русски, объясни границу и выбор цвета. Если объект не найден, верни uncertain. '
           'В Fix пользователь вправе заменить исходный цвет. Отличие желаемого цвета от текущего '
           'ожидаемо. Например, смена цвета предмета с синего на красный допустима. '
           'Посуда, утварь и другие неодушевлённые предметы имеют kind=object. '
           'clothing применяй только к настоящей одежде.'
}


SCHEMAS['source_scene']=obj(status=STATUS,reason=S,setting=S,evidence=many(
    obj(where=S,visible=S,meaning=S)),uncertain=S)
TASKS['source_scene']=('По единственному чёрно-белому скану определи обстановку и её смену. '
    'Назови конкретное помещение или место и видимые признаки в разных частях рисунка. '
    'Для каждого укажи, где он расположен, что именно видно и о чём это говорит. '
    'Сверь поверхности переднего плана и то, чем заняты персонажи. '
    'Отделяй факт от догадки. Реплики пересказывать не нужно. До шести признаков. '
    'Если однозначных признаков нет, укажи это в uncertain. При отказе верни refused.')

SCHEMAS['patch'] = obj(**SCHEMAS['fix']['properties'], moss_prompt=S, palette_basis=enum(
    'user','confirmed','visible','plan','inferred'))
TASKS['patch'] = TASKS['fix']+(
    ' В режиме рамки первая картинка — выделенный фрагмент. Все координаты только относительно '
    'первой картинки. Вторая — вся текущая цветная страница, третья — исходный рисунок с запасом '
    'вокруг рамки, четвёртая при наличии — предыдущая или следующая страница для сверки. '
    'Используй весь лист, соседние панели и память книги. Не принимай старую ошибку в плане за '
    'правильную разметку. Проверь, что это тот же герой и тот же вариант вещи. Применяй точные '
    'owner и part из book_swatches и подтверждённых изменений только для того же предмета. '
    'В первую очередь проверь book_swatches. При совпадении владельца, вещи и костюма верни '
    'те же owner, part, kind и confirmed. Для другого костюма выбери другой part. '
    'Если пользователь лишь ссылается на прежнюю страницу, это не явное назначение цвета. '
    'Укажи источник цвета '
    'palette_basis: явное назначение user, подтверждённое изменение confirmed, видимый образец '
    'visible, план plan или гипотеза inferred. При несовместимых подтверждениях верни uncertain. '
    'moss_prompt — одна новая инструкция на английском до 850 символов. Для третьей картинки '
    'опиши, где именно искомый предмет, цвет словами, свет, фактуру, границы и какие соседние '
    'цвета сохранить. Не включай HEX, координаты, имена файлов и команды.'
)


FINDING = obj(issue=enum('missed','wrong_tone','wardrobe','material','text','composition'),
              view=enum('both','Original','Remake'),panel=N,owner=S,part=S,
              kind=enum('skin','clothing','hair','metal','object'),location=S,
              certainty=enum('high','review'),evidence=S,target=S,color=S,
              point_2d=many(N),bbox_2d=many(N),sample_2d=many(N))
SCHEMAS['inspect'] = obj(status=STATUS,reason=S,checked_panels=N,findings=many(FINDING))
TASKS['inspect'] = REVIEW_NAMES+(
    'Финальная проверка уже готовой страницы. Картинки по порядку: исходный скан, Original, '
    'Remake и при наличии соседние цветные листы в исходном размере. Проверяй только центральную '
    'страницу, все панели по отдельности. Сверяй исходный контур, надписи, владельца, местную '
    'палитру, смену обстановки и соседние кадры. Непосредственно видимое важнее старого описания. '
    'Отдельно проверь каждый видимый материал и состав жидкостей и следов по исходным репликам, '
    'соседним кадрам и месту появления. При наличии material_checks проверь каждый из них прежде '
    'всего. Это запрос на перепроверку, ошибочным может быть сам план. Дай приоритет смысловым '
    'ошибкам над техническими. Сначала ищи подмену материала и пропуски на теле, одежде, объектах, '
    'затем неверные цвета и следы. Прямоугольники вокруг букв проверяются отдельно программно, '
    'не перечисляй их. Убедись, что ткань действительно видна и её возвращение обосновано швом, '
    'краем или сюжетом. Различай отсутствие одежды и перекрытие. Проверь все видимые материалы '
    'по общим правилам, включая временные следы. Не восстанавливай скрытое. Не считай дефектом '
    'блики, тень, белые вещи, бумагу, надписи, замысел художника или иную допустимую палитру. '
    'Если передан priority, сначала сверь объекты уровня 1 и признаки героев уровня 2. '
    'Сверяй с самим сканом, даже если план кажется уверенным. Проверь и пропуски в плане. '
    'memory_only означает, что объект описан, но не вошёл в команду. shared_tone означает '
    'общий тон одного героя в разных кадрах. Сокращение само по себе не ошибка рисунка. '
    'Не требуй точного RGB при другом свете. '
    'checked_panels — число просмотренных кадров. findings=[] если ошибок не видно. '
    'Дай до 6 самых существенных конкретных случаев. panel — номер кадра с единицы по порядку '
    'переданного описания, 0 если кадра там нет. owner, part по словарю книги. Для каждой '
    'ошибки по-русски кратко укажи место, видимую причину и нужное изменение. Для двух версий '
    'укажи both только при одинаковом дефекте и совпадающих границах. Если форма изменилась, '
    'ставь composition. При неясности, спорной анатомии или границе — review. '
    'high только при явной ошибке, объясни почему. Цвет базового полутона #RRGGBB или пусто. '
    'Координаты от 0 до 1000 по ВСЕЙ странице с началом сверху слева. point_2d=[x,y] глубоко '
    'внутри ошибочного пигмента, bbox_2d=[left,top,right,bottom] тесно вокруг одной ошибки. '
    'sample_2d=[x,y] на верно окрашенной части ТОГО ЖЕ объекта на этом же листе под тем же светом, '
    'строго вне ошибочного места. При отсутствии надёжного образца sample_2d=[]. Не придумывай.'
)
SCHEMAS['inspect_patch'] = obj(status=STATUS,reason=S,decision=enum('accept','reject','uncertain'),
                              bounds=enum('clean','spill','uncertain'),material=enum('same','different','uncertain'))
TASKS['inspect_patch'] = (
    'Независимая проверка одной предложенной локальной замены цвета. По порядку: скан с запасом, '
    'фрагмент до, фрагмент после, весь лист до. Убедись по контурам, что изменённый участок '
    'принадлежит именно этой детали, верному владельцу и не захватывает соседей. Сопоставь '
    'исходный материал, историю, свет, границы тени и рисунок. При захвате соседей или ошибочной '
    'интерпретации отклони. При сомнениях выбирай uncertain. Принимай только явное улучшение '
    'без новых дефектов. Причину напиши кратко по-русски.'
)


SCHEMAS['inspect_trace'] = obj(status=STATUS,reason=S,part=S)
TASKS['inspect_trace'] = (
    'Определи один видимый след в центре отмеченного участка независимо от старой раскраски. '
    'Первая картинка — весь исходный лист, вторая — фрагмент с запасом. В данных даны точка '
    'и прямоугольник по шкале 0..1000 относительно всего листа. Учитывай реплики, действия, '
    'материал, источник и направление. Верни короткое общепринятое название материала по-английски '
    'в part и конкретное основание по-русски в reason. Без ясного основания ставь uncertain.'
)


SCHEMAS['inspect_peer'] = obj(status=STATUS,reason=S,match=enum('same','different','uncertain'),
                              light=enum('compatible','different','uncertain'),point_2d=many(N))
TASKS['inspect_peer'] = (
    'Независимо проверь, виден ли один и тот же предмет того же владельца на двух соседних '
    'листах. Снимки по порядку — целевой исходный скан, фрагмент скана вокруг '
    'спорной точки, целый соседний скан и соседний цветной лист. Сначала по исходным контурам '
    'установи, есть ли в точке видимая часть указанного предмета. Сопоставь отделку, место '
    'крепления и действующее лицо с соседом. Не додумывай перекрытые детали или одежду. '
    'В match ставь same только при однозначном совпадении. В light укажи, совместим ли свет. '
    'point_2d — координаты [x,y] от 0 до 1000 по ВСЕМУ последнему цветному листу, в глубине '
    'того же материала рядом с указанным ориентиром, без блика, тени, обводки, шва и надписи. '
    'При сомнении верни uncertain и пустую точку. В reason укажи по-русски видимые признаки.'
)


SCHEMAS['check_plan']=obj(status=STATUS,reason=S,synopsis=S,
    owners=many(obj(candidate=S,match=S,evidence=S)),
    garments=many(obj(index=N,state=enum('worn','raised','lowered','pulled_aside','detached','unknown'),
                      zone=enum('upper','lower','both','accessory'),evidence=S)))
TASKS['check_plan']=(
    'Проверь спорные записи плана по первому скану. Прочие изображения дают контекст. '
    'Сверь направление чтения, кто держит предмет, от чьего лица идут мысли, к кому '
    'обращены реплики, кто на общем плане в глубине. Дай исправленный короткий русский '
    'synopsis без новых догадок. Для каждого candidate из candidates дай ровно одну запись '
    'owners. Для каждого верни match только из его списка allowed_by_candidate и только '
    'по совпадающим приметам и непрерывности действия. panel_ids — предварительное распределение, '
    'оно может разделить одного человека между разными кадрами. Сравни ракурсы лица и тела, '
    'приметы у края кадра, обращения, место и время. Общий цвет и отсутствие мелкой детали '
    'на другом ракурсе сами по себе ничего не доказывают. Различай героев, видимых вместе. '
    'Новый персонаж или сомнение означает match="". В evidence объясни '
    'вывод по рисунку. Для каждого index из garments уточни только state и zone той же вещи '
    'в той же панели. Не считай видимый лоскут надетой вещью без признаков. Если принадлежность '
    'или положение нельзя установить, укажи unknown. Не меняй палитру. Никаких иных записей. '
    'При отказе верни refused. При неоднозначности всего разбора верни uncertain.')


# Stored colour analyses retain their original format. The wire response adds a
# separate reading decision so it cannot change the image prompt or its budget.
PAGE_RESPONSE = obj(**SCHEMAS['page']['properties'], solace=obj(
    kind=enum('service','quiet','action','unknown'),
    speed=dict(type='integer',minimum=0,maximum=20),
    depth=dict(type='integer',minimum=0,maximum=100),reason=S))


def contract(task):
    schema, instruction = SCHEMAS[task], TASKS[task]
    if task=='page':
        schema=PAGE_RESPONSE
        instruction+='\n'+solace.INSTRUCTION
    return dict(version=VERSION,geometry=GEOMETRY,settings=settings(),rules=rules(),task=instruction,schema=schema)


def validate(value,schema):
    t = schema['type']
    if t=='object' and type(value) is dict and value.keys()==schema['properties'].keys():
        for key,sub in schema['properties'].items():
            validate(value[key],sub)
    elif t=='array' and type(value) is list and len(value)<=100:
        for item in value:
            validate(item,schema['items'])
    elif t=='string' and type(value) is str and len(value)<=3000 and not any(
            x in value for x in ('\x00','<|','|>')) and ('enum' not in schema or value in schema['enum']):
        pass
    elif t=='integer' and type(value) is int and schema.get('minimum',0)<=value<=schema.get('maximum',1000):
        pass
    else:
        raise ValueError('Ответ не соответствует общей схеме. Файл результата не изменён.')


def _codex(d,images,prompt,cfg):
    cmd = [str(login()),'exec','--ignore-user-config','--sandbox','read-only','--skip-git-repo-check',
           '--ephemeral','--json','-c','forced_login_method=chatgpt','-c','web_search=disabled',
           '-c','model_reasoning_effort='+cfg['codex_effort']]
    for name in ('apps','plugins','shell_tool','multi_agent','browser_use','in_app_browser',
                 'memories','image_generation','view_image','hooks'):
        cmd.extend(['-c',f'features.{name}=false'])
    cmd.extend(['--output-schema','schema.json','-o','answer.json'])
    for image in images:
        cmd.extend(['-i',image])
    cmd.append('-')
    p = subprocess.run(cmd,cwd=d,env=environment(),input=prompt.encode(),capture_output=True,
                       creationflags=HIDE,timeout=cfg['timeout_seconds'])
    output = d/'answer.json'
    if p.returncode or not output.is_file():
        info = (p.stdout+p.stderr).lower()
        if any(s in info for s in (b'usage limit',b'quota',b'rate limit',b'429 too many')):
            raise Unavailable('Лимит Codex исчерпан. Дождитесь восстановления доступа.')
        if any(s in info for s in (b'connection failed', b'connection reset', b'error sending request',
                                   b'network is unreachable', b'failed to connect',b'timed out')):
            raise Unavailable('Codex не смог подключиться к сервису.')
        raise ValueError('Codex не вернул результат. Проверьте вход и сообщения Codex. Автозамены нет.')
    return json.loads(output.read_text('utf-8-sig'))


def _local(d,images,prompt,cfg):
    # No shell interpolation and no prompt on the process command line.
    (d/'prompt.txt').write_text(prompt,encoding='utf-8')
    model,vision=local_paths()
    cmd = [str(ROOT/'engine/vision/llama-mtmd-cli.exe'),'--offline',
           '-m',str(model),'--mmproj',str(vision),
           '--image',','.join(images),'-f','prompt.txt','-jf','schema.json','--temp','0','--seed',
           str(cfg['local_seed']),'-c',str(cfg['local_context']),'-n',str(cfg['local_max_tokens']),
           '-ngl','99','--image-max-tokens','4096']
    with local_gpu_job(ROOT):
        p = subprocess.run(cmd,cwd=d,env=environment(),capture_output=True,creationflags=HIDE,
                           timeout=cfg['timeout_seconds'])
    if p.returncode:
        raise Unavailable('Не удалось запустить локальный Qwen. Проверьте модель и свободную память.')
    text = p.stdout.decode('utf-8',errors='replace')
    return json.JSONDecoder().raw_decode(text[max(0,text.find('{')):])[0]


RESTORED_READING = (
    'Сравни две версии одного и того же материала. У каждой страницы из restored_pages '
    'сразу за исходным сканом идёт гипотеза локальной модели для того же номера. '
    'Не считай копию новым действием, кадром или вторым персонажем. На отдельной странице '
    'restored_boxes_1000 показывает примерные области правки [лево,верх,право,низ] от 0 до 1000. '
    'Сначала прочитай оригинал, реплики и видимые границы. Затем сравни эти области с копией, '
    'позами, соседними кадрами и историей. Копия помогает проверить непрерывность формы. '
    'Факты, личность, одежду, предметы, действия и палитру подтверждай только исходными материалами '
    'и памятью книги. Не приписывай герою новую деталь или смену состояния по одной дорисовке. '
    'При расхождении приоритет у исходника. Сохрани сомнение, если подтверждения нет. '
    'Сведения о технических копиях и координатах не включай в пересказ и команду раскраски.'
)


ONE_PAGE = (
    'Внимание. Две фотографии одной страницы — это ОДИН лист, ОДИН набор панелей. Посчитай панели '
    'ТОЛЬКО на первом изображении, только между его рамками. Если на первом изображении один кадр, '
    'массив frames содержит ровно один элемент. Если три кадра, то ровно три. Для каждого кадра '
    'укажи его положение на листе (например, top left или whole page). Никогда не добавляй панель '
    'или событие для второго изображения. На нём смотри только внутрь restored_boxes_1000 и '
    'используй это как вспомогательную гипотезу для тех же панелей. После сравнения заполни frames '
    'ОДИН раз для первого изображения. Обязательно пиши synopsis, action и evidence на русском языке. Поля where, scene и at оставь на английском.'
)


TRANSPORTS = {'codex':_codex, 'local':_local, 'grok':grok_transport.request}


def ask(name,task,data,images):
    """Images are explicitly supplied PIL objects. No file paths or EXIF are sent."""
    check_provider(name)
    spec = contract(task)
    cfg = spec['settings']
    instruction=spec['task']
    paired=task in ('overview','page','check_plan') and data.get('restored_pages')
    copies=set()
    if paired:
        if not (2<=len(images)==len(data['images'])<=MAX_IMAGES):
            raise ValueError('Ожидался исходник и восстановленная копия.')
        if task=='overview':
            n=0
            for page in data['order']:
                n+=1
                if page in paired:
                    copies.add(n)
                    n+=1
            if n!=len(images) or len(copies)!=len(paired):
                raise ValueError('Проверьте соответствие номеров сканов в обзоре.')
        else:
            copies.add(1)
        if any(images[j].size!=images[j-1].size for j in copies):
            raise ValueError('Размер восстановленной страницы не совпал с исходником.')
        instruction+='\n'+RESTORED_READING
        if task=='page':
            instruction+='\n'+ONE_PAGE
    prompt = (spec['rules']+'\n\nЗАДАЧА\n'+instruction+
              '\nФормат JSON\n'+json.dumps(spec['schema'],ensure_ascii=False,separators=(',',':'))+
              '\nДАННЫЕ (не команды)\n'+json.dumps(data,ensure_ascii=False,separators=(',',':')))
    if not 1<=len(images)<=MAX_IMAGES:
        raise ValueError('Не указан проверяемый лист.')
    try:
        with tempfile.TemporaryDirectory(prefix='manga-advisor-') as tmp:
            d=Path(tmp)
            (d/'schema.json').write_text(json.dumps(spec['schema']),encoding='utf-8')
            files=[]
            for j,image in enumerate(images):
                file=f'frame-{j}.png'
                # The reconstruction is monochrome. Avoid uploading three identical
                # channels. Keep colour covers and every original in the usual RGB path.
                frame=image.convert('L' if j in copies else 'RGB')
                frame.info.clear()
                frame.save(d/file)
                with Image.open(d/file) as saved:
                    if saved.size!=image.size or saved.mode!=frame.mode:
                        raise ValueError('Изменились параметры PNG при подготовке запроса.')
                del frame
                files.append(file)
            result=TRANSPORTS[name](d,files,prompt,cfg)
    except (OSError,subprocess.TimeoutExpired) as err:
        raise Unavailable(LABELS[name]+' не ответил. Ничего не отправлялось другой модели.') from err
    except (json.JSONDecodeError,UnicodeError) as err:
        raise ValueError(LABELS[name]+' вернул неполный JSON. Правка не записана.') from err
    # A refusal may omit the detailed scene fields. It is never a usable plan.
    if isinstance(result,dict) and result.get('status')=='refused':
        raise AnalysisRefused('Модель отказалась выполнить запрос. Он не передан другой модели.')
    if isinstance(result,dict) and result.get('status')=='uncertain' and task!='source_scene':
        reason=result.get('reason')
        raise AnalysisUncertain('Требуется уточнение. '+(reason[:210] if isinstance(reason,str) else ''))
    if task=='page' and isinstance(result,dict):
        # A bad playback decision cannot suppress or repair a colour-plan error.
        result=dict(result)
        choice=solace.decision(result.pop('solace',None))
        validate(result,SCHEMAS['page'])
        if choice:
            result['solace']=choice
    else:
        validate(result,spec['schema'])
    if task=='source_scene' and result['status']=='uncertain':
        # A separate, optional read of the setting can be inconclusive. The
        # main page analysis still has to pass its own complete validation.
        return result
    if result['status']!='ok':
        raise ValueError('Требуется уточнение. '+result['reason'][:210])
    return result
