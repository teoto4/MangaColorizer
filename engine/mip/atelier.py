"""Local illustration experiments for Character Studio. No guide or colour changes."""
from datetime import datetime
from pathlib import Path
import subprocess
import threading
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from . import atelier_plan as plan, atelier_store as store, portrait_score, atelier_pose
from .runtime import digest, local_gpu_job
from .studio_render import vram_monitor


def plan_batch(root, request, folder, references):
    """For a solo series with no source, stage a separate neutral portrait first."""
    jobs = []
    layouts = []
    anchor = None
    if request['media']!='scene' and not request['first'] and request['cast'] not in plan.DUOS:
        pose = dict(request,style='cel',setting='portrait',light='day',outfit='formal',
                    adult=False,mood='neutral',pose='head',size='portrait',angle='front',text='',look='')
        job = plan.recipe(pose,[])
        anchor = folder/'anchor.png'
        job.update(output=str(anchor))
        jobs.append(job)
        layouts.append(('anchor',pose,'Пробный портрет'))
    for i,layout in enumerate(plan.layouts(request),1):
        key = f'{i:02d}'
        refs = [folder/(k+'.png') for k in ('first','second','look') if k in references]
        if anchor:
            refs.insert(0,anchor)
            layout = dict(layout,first='anchor')
        job = plan.recipe(layout,refs)
        if layout['style']=='nero':
            job.update(adapters=[store.nero(root)])
        if layout.get('profile'):
            from . import atelier_profiles
            if references['profile']['id']!=layout['profile']:
                raise ValueError('Изменился профиль персонажа.')
            atelier_profiles.attach(job,references['profile'])
        job.update(output=str(folder/(key+'.png')))
        label = (plan.MOODS[layout['mood']][0] if request['media']=='acting' else
                 plan.STYLES[layout['style']][0])
        if request['media']=='triptych':
            label = 'Кадр '+str(i)
        jobs.append(job)
        layouts.append((key,layout,label))
    if request.get('gesture'):
        from . import role_assets as role
        spec = role.specification(root)
        for job in jobs:
            job['geometry'] = dict(first=references['first']['copy_sha256'],
                                   gesture=references['gesture']['copy_sha256'],
                                   adapter=spec['files'][role.ADAPTER]['sha256'])
    if request.get('body'):
        control = atelier_pose.prepare(request['body'],folder)
        for job in jobs:
            job['body'] = control
    for job in jobs:
        job.update(stop_file=str(folder/'stop.request'))
    return jobs,layouts


def worker_script(root,jobs):
    return root/'engine'/('studio_moss.py' if jobs[0]['engine']=='moss4' else 'studio_anima.py')


def execute(root,folder,jobs,progress):
    py = root/'engine/studio_runtime/py/python.exe'
    worker = worker_script(root,jobs)
    store.write(folder/'jobs.json',jobs)
    with (folder/'engine.log').open('xb') as log:
        proc = subprocess.Popen([str(py),'-X','utf8','-u',str(worker),str(folder/'jobs.json')],
                                cwd=root/'engine',stdout=log,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                count = sum(Path(job['output']).is_file() for job in jobs)
                progress(done=count,total=len(jobs),message=f'Рисую кадр {min(count+1,len(jobs))} из {len(jobs)}')
                time.sleep(.65)
            return proc.returncode
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def page(images):
    """A complete top panel followed by the right and left panels. No cropping."""
    gap,margin,edge = 24,36,4
    (w,h),(side,height),last = [im.size for im in images]
    if last!=(side,height) or w<h:
        raise ValueError('Неожиданный формат трёх панелей.')
    width = 2*side+gap
    top = round(h*width/w)
    height_out = top+height+gap+2*margin
    out = Image.new('RGB',(width+2*margin,height_out),'white')
    layout = []
    for im,(x,y) in zip(images,[(margin,margin),(margin+side+gap,margin+top+gap),(margin,margin+top+gap)]):
        if not layout:
            im = im.resize((width,top),Image.Resampling.LANCZOS)
        out.paste(ImageOps.expand(im,border=edge,fill=(16,18,22)),(x-edge,y-edge))
        layout.append([x,y,x+im.width,y+im.height])
    return out,layout


def read_art(path,job):
    with Image.open(path) as im:
        if im.mode!='RGB' or im.size!=(job['width'],job['height']):
            raise ValueError('Неожиданный размер кадра.')
        im.load()
        if np.asarray(im.convert('L')).std()<2:
            raise ValueError('Пустой кадр.')
        return im.copy()


def copy_image(image,target):
    with target.open('xb') as stream:
        image.save(stream,format='PNG')
    return digest(target)


def compact(job):
    return dict({k:v for k,v in job.items() if k not in ('output','stop_file','refs')},
                refs=[Path(v).name for v in job['refs']])


def submit_art(root,worker,results,run,request,jobs,layouts,refs,weights,start,code,peak,progress,db=None):
    results.mkdir(parents=True)
    reader = None
    error = None
    try:
        reader = portrait_score.Reader(root)
    except Exception as exc:
        error = str(exc)[:200]
    receipt = dict(version=plan.VERSION,run=run,request=request,weights=weights,references=refs,
                   worker=digest(worker_script(root,jobs)),planner=digest(Path(plan.__file__)),
                   frames=[],status='draft',peak_mib=peak,seconds=0,provenance='alternative')
    auditor = None
    try:
        from . import atelier_check, visible_traits
        if visible_traits.available(root):
            progress(message='Сверяю отдельные признаки персонажей',done=0,total=len(jobs))
            auditor = atelier_check.Auditor(root)
            receipt['visual_check'] = auditor.proof
    except Exception as exc:
        # A local evaluation add-on is optional. Never discard an existing render.
        receipt['visual_error'] = str(exc)[:200]
    page_images = []
    for job,(key,layout,title) in zip(jobs,layouts):
        source = Path(job['output'])
        if not source.exists():
            break
        progress(message='Проверяю лица и целостность кадров',done=len(receipt['frames']),total=len(jobs))
        try:
            image = read_art(source,job)
        except (ValueError,OSError) as exc:
            receipt['frame_error'] = str(exc)[:200]
            break
        sha = digest(source)
        trace = None
        if job.get('body'):
            try:
                trace = atelier_pose.check(source,job,sha)
            except (OSError,ValueError,TypeError,KeyError) as exc:
                receipt['frame_error'] = str(exc)[:200]
                break
        if job['engine']=='role31':
            try:
                from . import role_assets as role
                role.inputs(job,worker)
                trace = role.receipt(job,store.read(source.with_suffix('.role.json')),sha)
            except (OSError,ValueError,TypeError,KeyError) as exc:
                receipt['frame_error'] = str(exc)[:200]
                break
        if job.get('sides'):
            from . import atelier_space
            try:
                trace = atelier_space.verify(job,store.read(source.with_suffix('.spatial.json')),sha)
            except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
                receipt['frame_error'] = str(exc)[:200]
                break
        if job['engine']=='moss4':
            try:
                trace = store.read(source.with_suffix('.moss.json'))
                minimum = job['steps']-1
                if (trace['sha256']!=sha or len(trace['slg'])!=2 or min(trace['slg'])<minimum or
                        (job['refs'] and trace['read_count']<minimum)):
                    raise ValueError('MOSS не подтвердил работу референса.')
            except (OSError,ValueError,TypeError,KeyError) as exc:
                receipt['frame_error'] = str(exc)[:200]
                break
        adapters = []
        if job.get('adapters'):
            from . import atelier_profiles
            try:
                adapters = atelier_profiles.check_trace(job,store.read(source.with_suffix('.adapters.json')),
                                                         sha,refs.get('profile'))
            except (OSError,ValueError,TypeError,KeyError) as exc:
                receipt['frame_error'] = str(exc)[:200]
                break
        if layout['style']=='ink':
            image = image.convert('L').convert('RGB')
        result = results/(key+'.png')
        published = copy_image(image,result)
        if key!='anchor':
            page_images.append(image)
        scoring = [Path(p) for p in job['refs'] if Path(p).name!='look.png']
        try:
            if reader is None:
                raise ValueError(error)
            observations = reader.compare(scoring,result,expected=2 if layout['cast'] in plan.DUOS else 1)
        except Exception as exc:
            observations = dict(status='unavailable',reason=str(exc)[:200])
        if reader is not None and layout['cast'] in plan.DUOS:
            try:
                from . import atelier_heads
                observations['heads'] = atelier_heads.observe(reader.head,image)
            except Exception as exc:
                observations['heads'] = dict(status='unavailable',reason=str(exc)[:180])
        if job.get('sides'):
            observations['sides'] = atelier_space.observation(job,observations)
        if auditor is not None:
            try:
                observations['appearance'] = auditor.inspect(scoring,image,observations,layout['mood'])
            except Exception as exc:
                observations['appearance_error'] = str(exc)[:200]
        elif 'visual_error' in receipt:
            observations['appearance_error'] = receipt['visual_error']
        if job.get('body') or job['engine']=='role31':
            try:
                if job['engine']=='role31':
                    with Image.open(worker/'gesture.png') as posed:
                        sample = atelier_pose.transfer(posed)
                    observations['pose'] = atelier_pose.measure(
                        image,sample['body'],uncertain=sample['uncertain'])
                    observations['pose']['sample'] = sample
                else:
                    observations['pose'] = atelier_pose.measure(image,request['body'])
            except Exception as exc:
                observations['pose_error'] = str(exc)[:200]
        receipt['frames'].append(dict(id=key,title=title,seed=job['seed'],sha256=published,raw_sha256=sha,
            recipe=compact(job),observations=observations,monochrome=layout['style']=='ink',state='hypothesis'))
        if trace is not None:
            receipt['frames'][-1]['runtime'] = trace
        if adapters:
            receipt['frames'][-1]['adapters'] = adapters
    complete = len(receipt['frames'])==len(jobs)
    if request.get('body'):
        receipt['geometry_code'] = digest(Path(atelier_pose.__file__))
        receipt['adapter_code'] = digest(root/'engine/studio_pose.py')
    if complete and request['media']=='triptych':
        output,boxes = page(page_images)
        proof = copy_image(output,results/'page.png')
        receipt['frames'].append(dict(id='page',title='Страница',seed=request['seed'],sha256=proof,
            observations=dict(status='assembly',order=['01','02','03'],rects=boxes),state='hypothesis'))
    if not complete or code:
        receipt.update(status='stopped' if (worker/'stop.request').exists() and not code else 'incomplete')
    receipt['seconds'] = round(time.perf_counter()-start,2)
    store.write(results/'receipt.json',receipt)
    if receipt['frames']:
        store.record(root,run,receipt,db=db)
    if receipt['status']=='incomplete':
        raise ValueError('Серия неполная. Готовые кадры сохранены. Подробности в Logs/atelier/'+run)
    return receipt


def render(root,groups,run,request,progress,*,cache=None,db=None):
    if not store.RUN.fullmatch(run):
        raise ValueError('Неверный номер серии.')
    request = plan.validate(request)
    start = time.perf_counter()
    folder = store.local(root,store.LOGS/run)
    output = store.local(root,store.AREA/run)
    if output.exists():
        raise FileExistsError(run)
    folder.mkdir(parents=True)
    progress(message='Проверяю источники и версии моделей')
    references = store.store_sources(root,groups,request,folder)
    if request.get('profile'):
        from . import atelier_profiles
        references['profile'] = atelier_profiles.resolve(root,groups,request,db=db)
    jobs,layouts = plan_batch(root,request,folder,references)
    peaks = []
    event = threading.Event()
    with local_gpu_job(root):
        weights = store.verify(root,jobs,cache if cache is not None else {})
        monitor = threading.Thread(target=vram_monitor,args=(event,peaks),daemon=True)
        monitor.start()
        try:
            if (folder/'stop.request').is_file():
                code = 0
            else:
                code = execute(root,folder,jobs,progress)
        finally:
            event.set()
            monitor.join(5)
    return submit_art(root,folder,output,run,request,jobs,layouts,references,weights,start,code,
                      max(peaks,default=0),progress,db=db)


def new_run():
    return datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid4().hex[:10]


class Controller:
    """Started under the existing loopback session lock. Only one job at a time."""
    def __init__(self,root,groups):
        self.root,self.groups = root,groups
        self.originals = {}
        self.status = dict(phase='idle')
        self.cache = {}

    @property
    def busy(self):
        return self.status['phase'] in ('drawing','directing')

    def stop(self):
        current = self.status
        if current['phase']=='directing':
            current.update(stopping=True,message='Останавливаю подготовку')
        elif current['phase']=='drawing':
            directory = self.root/store.LOGS/current['run']
            if directory.exists():
                (directory/'stop.request').touch()
            current.update(stopping=True)

    def direct(self,data):
        """One local preview. Only applying it in the editor can change a future render."""
        from . import atelier_director
        if self.busy:
            raise ValueError('Дождитесь завершения текущего задания.')
        brief = atelier_director.prepare(data)
        key = new_run()
        active = dict(phase='directing',run=key,message='Подготавливаю описание сцены')
        self.status = active

        def cancelled():
            return bool(active.get('stopping'))

        def work():
            try:
                reply = atelier_director.propose(self.root,brief,cancelled)
                if cancelled():
                    raise InterruptedError()
                self.status = dict(phase='preview',run=key,proposal=reply)
            except InterruptedError:
                self.status = dict(phase='cancelled',run=key)
            except Exception as exc:
                self.status = dict(phase='error',run=key,message=str(exc)[:320])

        threading.Thread(target=work,daemon=False).start()
        return dict(run=key)

    def start(self,data):
        if self.busy:
            raise ValueError('Дождитесь завершения серии.')
        request = plan.validate(data)
        run = new_run()
        self.status = dict(phase='drawing',run=run,done=0,total=request['count'],message='Подготовка')
        def progress(**kwargs):
            self.status.update(**kwargs)
            if self.status.get('stopping'):
                self.stop()
                self.status.update(message='Завершаю текущий кадр')
        def work():
            try:
                output = render(self.root,self.groups,run,request,progress,cache=self.cache)
                self.status = dict(phase='done',run=run,stopped=output['status']=='stopped',
                                   count=len(output['frames']),seconds=output['seconds'])
            except Exception as exc:
                self.status = dict(phase='error',run=run,message=str(exc)[:320])
        threading.Thread(target=work,daemon=False).start()
        return dict(run=run)
