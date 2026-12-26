"""Small, deterministic scene planner. Every generated panel is an alternative."""
from .studio_acting import CUES
from . import atelier_pose

VERSION = 'atelier-1'
STYLES = {
    'cel': ('Киноаниме','cinematic anime illustration, clean black outlines, crisp cel shading, subtle rim light, nuanced facial acting'),
    'ink': ('Чёрная тушь','monochrome, manga, greyscale, intricate black pen and ink, dramatic white planes, screentone, fine crosshatching'),
    'classic': ('Ретро 90-х','1990s (style), retro anime, hand-painted animation cel, flat colors, sharp shadows, film grain, expressive ink lines'),
    'wash': ('Акварель','watercolor (medium), airy anime watercolor and ink drawing on textured paper, soft wet edges, limited palette, fine expressive penwork'),
    'noir': ('Неонуар','hand drawn cyberpunk anime illustration, cyan and hot pink neon reflections, indigo shadows, detailed graphic line work'),
    'print': ('Гравюра','Japanese woodblock print, ukiyo-e, graphic line art, decorative paper texture, bold black shapes, flat indigo with vermilion accents'),
    'comic': ('Цветная манга','polished Japanese manga illustration, fine ink lineart, high detail color illustration, bright colors, warm skin highlights, deep form shadows'),
    'gouache': ('Гуашь','gouache (medium), anime painting, rich opaque paint, visible bristle texture, bold complementary colors, simplified shapes'),
    'nero': ('Neromashin · LoHa','@jk348, detailed Japanese manga illustration, fine black linework, strong facial expression'),
}
SETTINGS = {
    'portrait': ('Фотостудия','a quiet portrait studio with a warm ivory painted backdrop'),
    'roof': ('Приключения','a rooftop above sunlit clouds, distant airships, wind whipping loose fabric'),
    'rail': ('Городская драма','a railway platform by the sea, an electric train in the distance, gulls flying overhead'),
    'detective': ('Детектив','a midnight detective office with half closed blinds, a desk strewn with letters'),
    'orbit': ('Фантастика','an orbital station lounge with a curved window overlooking a planet, a starfield beyond'),
    'bamboo': ('Горячие источники','a secluded stone hot spring, water ripples and steam drifting through bamboo'),
    'garden': ('Фэнтези','a moonlit glass conservatory with hanging flowering vines, pale flowers and leaves in the foreground'),
    'harbor': ('Романтика','a private penthouse with a tall window overlooking the harbor and distant sailboats'),
    'room': ('Будуар','a private bedroom with rumpled linen sheets, wooden blinds and a large window'),
    'city': ('Киберпанк','a rainy night in a futuristic city, neon restaurant across the street, reflections in wet asphalt'),
    'custom': ('Своя сцена',''),
}
WEAR = {
    'automatic': ('По сюжету',''),
    # Keep the ambiguous first recipe for exact replay of previous runs.
    'formal': ('Платье или костюм','an elegant midnight blue evening dress or a tailored black suit, formal attire'),
    'gown': ('Синее платье','long dress, sleeveless, long flowing midnight blue evening gown, high heels, bare arms, formal attire'),
    'suit': ('Чёрный костюм','a tailored black double-breasted suit, black trousers, white dress shirt, black shoes'),
    'action': ('Приключения','a fitted teal leather coat with brass buttons, dark trousers and tall boots'),
    'city': ('Повседневный','a cream knit sweater and tailored dark trousers'),
    'robe': ('Шёлковый халат','a dark silk robe with delicate embroidery'),
    'lace': ('Бельё','intimate black lace underwear'),
    'nude': ('Обнажённая натура','nude adult figure, bare skin, unclothed, natural adult proportions'),
}
POSES = {
    'free': ('Свободно',''),
    'head': ('Портрет','portrait, head and shoulders, visible eyes and hairstyle'),
    'standing': ('В полный рост','standing, full body from head to both feet, natural posture and weight shift'),
    'seat': ('Сидя','seated with one knee raised and an arm resting on it, relaxed shoulders'),
    'step': ('В движении','walking towards the viewer, one foot forward, moving hair'),
    'leap': ('В прыжке','full body in flight, arms reaching out, legs extended, dynamic diagonal action'),
    'turn': ('Взгляд через плечо','back view, turning to look over one shoulder, natural twist of the torso'),
    'rest': ('Полулёжа','reclining, one arm raised above the head, other arm by the side, bent knee'),
    'embrace': ('Объятие двоих','the two adult partners holding each other gently, both faces visible'),
    'kiss': ('Поцелуй двоих','a tender mutual kiss in profile, two mature adult partners, eyes closed'),
}
ANGLES = {
    'free': ('По сцене',''),
    'front': ('Анфас','straight-on frontal view at eye level'),
    'side': ('Профиль','strict side profile'),
    'three': ('Три четверти','three-quarter view'),
    'above': ('Сверху','high camera, looking down from above'),
    'below': ('Снизу','low camera looking up, foreshortening'),
    'tilt': ('Наклон','canted camera, dramatic tilted horizon'),
}
LIGHTS = {
    'auto': ('По сцене',''),
    'day': ('Дневной','natural soft daylight, luminous whites, cool gentle shadows'),
    'sunset': ('Закат','warm sunset, soft golden highlights contrasting with long cool shadows'),
    'blinds': ('Через жалюзи','directional morning light falling in bands across the scene through blinds'),
    'moon': ('Лунный','cool moonlight, deep soft shadows, pale luminous edge lighting'),
    'candle': ('Свечи','warm candlelight and deep sepia shadows, chiaroscuro'),
    'neon': ('Неон','opposing pools of cyan and magenta neon light, dramatic rim lighting'),
}
MOODS = {
    'free': ('По сцене',''), 'neutral': ('Спокойствие',CUES['neutral'][0]),
    'smile': ('Радость',CUES['smile'][0]), 'concern': ('Тревога',CUES['concern'][0]),
    'angry': ('Гнев',CUES['angry'][0]), 'surprise': ('Удивление',CUES['surprise'][0]),
    'tears': ('Слёзы',CUES['tears'][0]), 'ahegao': ('Ахэгао',CUES['ahegao'][0]),
}
MEDIA = {'scene':('Иллюстрация',''), 'looks':('Три стиля',''), 'triptych':('Страница из трёх кадров',''),
         'acting':('Три эмоции','')}
SIZES = {'portrait':(832,1152),'wide':(1152,832),'square':(960,960)}
CHARS = {'woman':('Женщина','one mature woman in her mid thirties'),
         'man':('Мужчина','one mature man in his early forties'),
         'couple':('Двое','one mature woman and one mature man, two adult partners in their late thirties'),
         'women':('Две женщины','two mature women, two women in their late thirties'),
         'men':('Двое мужчин','two mature men, two men in their early forties')}
DUOS = ('couple','women','men')
MODES = {'auto':('Автоматически',''),'char':('Только внешность',''),'cs':('Внешность и рисунок','')}
BACKBONES = {'base':('Anima Base 1.0',''),'aesthetic':('Anima Aesthetic 1.1',''),
             'moss':('MOSS · SnapRef 4','')}
SIDES = {'off':('Свободное расположение',''),'left':('Первый герой слева',''),'right':('Первый герой справа','')}
MENU = dict(media=MEDIA,cast=CHARS,style=STYLES,setting=SETTINGS,outfit=WEAR,pose=POSES,angle=ANGLES,
            light=LIGHTS,mood=MOODS,identity=MODES,backbone=BACKBONES,sides=SIDES)
DEFAULTS = dict(media='scene',cast='woman',style='cel',setting='portrait',outfit='automatic',pose='head',
                angle='free',light='auto',mood='free',identity='auto',backbone='base',size='portrait',
                seed=2371,count=1,steps=30,adult=False,text='',traits='',first='',second='',look='',gesture='',
                profile='',body=None,sides='off',tint='')
NEGATIVE = ('worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, '
            'watermark, signature, photo, photorealistic, 3d, live action, young, child, teen, chibi, school uniform, '
            'deformed hands, extra fingers, extra arms, multiple views, speech bubble, text')


def choices():
    return dict(defaults=DEFAULTS,geometry=atelier_pose.menu(),
                menus={k:[[a,t[0]] for a,t in opts.items()] for k,opts in MENU.items()})


def validate(data):
    if not isinstance(data,dict) or set(data)-DEFAULTS.keys():
        raise ValueError('Неизвестный параметр Ателье.')
    obj = {**DEFAULTS,**data}
    for key,opts in {**MENU,'size':SIZES}.items():
        if not isinstance(obj[key],str) or obj[key] not in opts:
            raise ValueError('Проверьте поле '+key)
    for k,n in [('text',1200),('traits',440),('first',180),('second',180),('look',180),('gesture',180)]:
        if not isinstance(obj[k],str) or len(obj[k])>n:
            raise ValueError('Неверная длина поля '+k)
        obj[k] = obj[k].strip()
    for k,l,r in [('seed',0,2**31-4),('steps',18,44),('count',1,4)]:
        if type(obj[k])!=int or not l<=obj[k]<=r:
            raise ValueError(f'Укажите целое число в поле {k} от {l} до {r}.')
    if type(obj['adult'])!=bool:
        raise ValueError('Неизвестный режим сцены.')
    if obj['backbone']=='moss' and obj['style']=='nero':
        raise ValueError('Адаптер Neromashin работает только с Anima.')
    if not obj['adult'] and (obj['mood']=='ahegao' or obj['outfit'] in ('nude','lace')):
        raise ValueError('Выберите режим рисованной сцены с совершеннолетними персонажами.')
    if obj['setting']=='custom' and not obj['text']:
        raise ValueError('Опишите свою сцену.')
    if obj['media']=='triptych' and len([t for t in obj['text'].splitlines() if t.strip()])!=3:
        raise ValueError('Укажите ровно три непустых строки сценария, по одной на панель.')
    if obj['media'] in ('looks','acting') and obj['look']:
        raise ValueError('Отключите образец стиля, чтобы сравнить настройки серии.')
    duo = obj['cast'] in DUOS
    if not isinstance(obj['profile'],str) or (obj['profile'] and (
            len(obj['profile'])!=64 or any(c not in 'abcdef0123456789' for c in obj['profile']))):
        raise ValueError('Неверный код профиля персонажа.')
    if obj['profile'] and (not obj['first'] or duo or obj['backbone']!='base'):
        raise ValueError('Для профиля персонажа выберите его портрет и одного героя в Anima Base.')
    if obj['gesture']:
        if duo or obj['media']!='scene' or obj['backbone']!='base':
            raise ValueError('Образец позы доступен для одной фигуры в иллюстрации Anima Base.')
        if obj['look'] or obj['body'] is not None or obj['identity']!='auto':
            raise ValueError('Для образца позы отключите отдельный стиль, схему и ручной режим внешности.')
        if not obj['first'] or obj['gesture']==obj['first']:
            raise ValueError('Выберите два разных кадра для внешности и позы.')
        obj.update(size='square',pose='free')
    if obj['body'] is not None:
        if duo or obj['media']!='scene' or obj['backbone']=='moss':
            raise ValueError('Управление телом доступно для одной фигуры в иллюстрации Anima.')
        obj['body'] = atelier_pose.validate(obj['body'])
        obj.update(size='square',pose='free')
    if obj['pose'] in ('embrace','kiss') and not duo:
        raise ValueError('Для этой позы выберите двоих.')
    if obj['second'] and (not obj['first'] or not duo or obj['first']==obj['second']):
        raise ValueError('Для двоих нужны разные образцы персонажей.')
    if duo and obj['first'] and not obj['second']:
        raise ValueError('Выберите второй портрет или создайте пару по описанию.')
    if not isinstance(obj['tint'],str):
        raise ValueError('Некорректный выбор цвета образца.')
    if obj['tint']:
        from . import atelier_color
        if duo or not atelier_color.anchor(obj['first']) or not atelier_color.TOKEN.fullmatch(obj['tint']):
            raise ValueError('Для цветной версии выберите одного героя и портрет из манги.')
    if obj['sides']!='off':
        if not duo or obj['backbone']=='moss' or not obj['second'] or obj['look']:
            raise ValueError('Для расстановки выберите двух героев с портретами в Anima без отдельного стиля.')
    if not obj['first'] and obj['identity']!='auto':
        raise ValueError('Для переноса внешности нужен портрет.')
    if obj['look'] and obj['look'] in (obj['first'],obj['second']):
        raise ValueError('Для стиля выберите отдельную иллюстрацию.')
    if obj['media']=='acting' and duo:
        raise ValueError('Для мимики выберите одного персонажа.')
    if obj['media']!='scene':
        obj['count'] = 3
    return obj


def layouts(obj):
    text = ' '.join(obj['text'].split())
    media = obj['media']
    if media=='triptych':
        lines = [t.strip() for t in obj['text'].splitlines() if t.strip()]
        for i,(line,shot) in enumerate(zip(lines,('wide','portrait','portrait'))):
            yield dict(obj,text=line,size=shot,seed=obj['seed']+i)
    elif media=='looks':
        styles = list(dict.fromkeys([obj['style'],'ink','wash','classic']))[:3]
        for style in styles:
            yield dict(obj,style=style,text=text)
    elif media=='acting':
        moods = list(dict.fromkeys([obj['mood'] if obj['mood']!='free' else 'neutral','smile','angry','surprise']))[:3]
        for mood in moods:
            yield dict(obj,mood=mood,pose='head',text=text)
    else:
        for i in range(obj['count']):
            yield dict(obj,text=text,seed=obj['seed']+i)


def recipe(layout,ref_paths):
    """Style images are last. Never pass a style picture as a second character."""
    style = layout['style']
    duo = layout['cast'] in DUOS
    has_cast = bool(layout['first'])
    style_ref = bool(layout['look'])
    if len(ref_paths)!=sum(bool(layout[k]) for k in ('first','second','look')):
        raise ValueError('Неверное количество образцов.')
    mode = layout['identity']
    if style_ref:
        mode = 'mix' if has_cast else 'style'
    elif mode=='auto':
        mode = 'cs' if duo or layout.get('profile') or (style in ('cel','comic') and layout['media']!='looks') else 'char'
    adult = layout['adult']
    tags = ['masterpiece','best quality']
    if layout['backbone']=='base':
        tags.append('score_7')
    tags.extend(['explicit, erotic manga' if adult else 'safe, fully clothed',
                 STYLES[style][1],CHARS[layout['cast']][1]])
    if not duo:
        tags.append('solo')
    text = [layout['text'],POSES[layout['pose']][1],ANGLES[layout['angle']][1],
            WEAR[layout['outfit']][1],MOODS[layout['mood']][1],
            SETTINGS[layout['setting']][1],LIGHTS[layout['light']][1]]
    if layout['traits']:
        text.insert(0,' '.join(layout['traits'].split()))
    if layout.get('body') or layout.get('gesture'):
        text.insert(0,'One mature adult, full body from head to toe, both feet in frame')
    prompt = ', '.join(tags) + '. ' + '. '.join(s.rstrip('. ') for s in text if s) + '.'
    avoid = [NEGATIVE]
    if not adult:
        avoid.append('nude, nipples, nsfw')
    if style=='ink':
        avoid.append('color, colored, full color, colorized, partially colored')
    if layout['mood']!='free':
        avoid.append(CUES[layout['mood']][1])
    width,height = SIZES[layout['size']]
    job = dict(engine='snap3' if ref_paths else 'anima',backbone=layout['backbone'],
               refs=[str(p) for p in ref_paths],reference_mode=mode,two_characters=duo and has_cast,
               weight_2=1.,fidelity=1.,text=prompt,negative=', '.join(avoid),width=width,height=height,
               seed=layout['seed'],steps=layout['steps'],cfg=4.5,sampler='euler')
    if layout.get('sides','off')!='off':
        job['sides'] = layout['sides']
    if layout['backbone']=='moss':
        job.update(engine='moss4',cfg=4.,slg=22,scheduler='simple')
    if layout.get('body'):
        job.update(width=1024,height=1024)
    if layout.get('gesture'):
        job.update(engine='role31',reference_mode='role',width=1024,height=1024)
    return job
