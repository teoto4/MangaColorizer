"""An old PNG is evidence only when its complete numerical request matches this book."""
from .cloth_book import ensure,full_geometry
from .runtime import digest
from . import moss_native


VERSION='moss-verified-replay-1'

# 82780218 -> portable reader. Only the origin of the verified text cache
# and the profile preflight changed. No other historical engine is accepted.
EARLIER=('8a2ef79b45990331b76b9d1f9fcb6e12feea5811f1771341db74bfc2992baf68',
         'fb81af7233f415663bff068ed9286ead9aea893af72509f8aabdcc3b5b3e5210')
PORTABLE=('0d27347a941a06d8c70527338dcdccbb48ee0e11e895b2a8e51d32e159b1cabf',
          '38aee77205866b2e583f038f8601d5694e387e7bcbc7c58097b3048ad4c40cfc')


def request(setup,card,profile,regulation):
    """Ignore book-internal numbering only. Include the full sampler input, even unused mask IDs."""
    return dict(adapter=setup['proof'],gain=setup['strength'],source=card['source'],
                scan=card['scan']['sha256'],hint=card['hint']['sha256'],mask=card['mask']['sha256'],
                study=profile['study']['sha256'],train=profile['train'],colours=profile['colours'],
                controller=setup.get('palette'),targets=regulation)


def validate_setup(original,proposed):
    ensure(original.get('capture') is True and proposed.get('capture') is True and
           proposed['schema']=='moss-guided-native-1' and proposed['strength']==1.,
           'Нет полного подтверждения вызова MOSS.')
    old=original['script'],original['contracts']
    new=proposed['script'],proposed['contracts']
    ensure(old==new or (old==EARLIER and new==PORTABLE),'Изменилась версия вычислений MOSS.')
    # The validated numerical guide and regions have different manifest hashes when
    # only the index or the home folder changes. All other values must be identical.
    expected=dict(original,script=new[0],contracts=new[1],guide=proposed['guide'])
    if 'regions' in original and 'regions' in proposed:
        expected['regions']=proposed['regions']
    ensure(expected==proposed,'Режим генератора, веса или управление цветом отличаются.')


def validate_request(earlier,current):
    different=sorted(k for k in set(earlier)|set(current) if earlier.get(k)!=current.get(k))
    ensure(not different and earlier==current,'Изменились поля MOSS — '+', '.join(different))


def validate_native(entry,native,size,env):
    width,height=full_geometry(*size)
    header=native['receipt']
    text=header['text']
    mem=header['memory']
    latent=entry['latent']
    ensure(native['version']==moss_native.FULL_VERSION and native['code']==env['native'] and
           native['model']==env['implementation'] and native['weights']==env['weights'] and
           native['source']==entry['scan'] and native['sha256']==entry['raw'] and
           native['size']==size==entry['cue']['size'] and
           native['padded']==[width,height]==entry['cue']['padded'] and
           native['padding']=='edge-right-bottom','Исходная сетка, версия или размеры отличаются.')
    ensure(native['cache']['shape']==[1,42,2,width*height//256,3072] and
           native['cache']['calls']==1 and 0<=native['cache']['hot']<=6 and
           latent['file']=='final.safetensors' and latent['shape']==[1,128,height//16,width//16],
           'Не подтверждены размеры тензоров.')
    ensure(header['manifest']==env['weights']['model'] and mem['loader']==env['loader'] and
           mem['author_layers']==env['layers'] and mem['author_scale']==1. and
           (header['seed'],header['steps'],header['cfg'],header['sampler'],header['layers'])==(7,30,3,'er_sde',252)
           and header['peak_torch_mib']==entry['peak'] and
           all(text[k]==env['text'][k] for k in ('key','sha256')),
           'Параметры MOSS или текстовые признаки изменены.')


def verify_copy(mark,log,folder):
    """Standalone verification after the research tree has been archived."""
    old=log['entry']
    witness=log['witness']
    ensure(log['version']==VERSION and mark['replay']==digest(folder/'replay.json') and
           log['to']=={k:mark.get(k) for k in ('index','setup','guide','constraint')} and
           witness['index']==old['index'] and witness['receipt']==old['native'] and
           witness['source']==old['source'] and witness['render']==old['setup'] and
           witness['adapter']==log['request']['adapter']['sha256'] and
           log['request']['source']['sha256']==old['source'] and
           log['request']['scan']==old['scan'] and log['request']['hint']==old['hint'] and
           all(mark.get(k)==old.get(k) for k in ('raw','native','scan','cue','source','hint','elapsed','peak',
                                                'latent','sampler')) and
           old['latent']['sha256']==digest(folder/'final.safetensors'),
           'Подтверждение перенесённого результата изменено.')
    validate_setup(log['setup'],log['target'])
