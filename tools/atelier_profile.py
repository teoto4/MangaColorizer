"""Register or recover a locally trained portrait LoRA for Atelier."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier_profiles as profiles
from mip.runtime import local_gpu_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--portrait',help='Generated portrait token, RUN.FRAME')
    mode.add_argument('--restore',type=Path,help='Folder with profile.json and character.safetensors')
    mode.add_argument('--sample',help='Unique key of an original manga crop in the private training set')
    parser.add_argument('--cast',choices=('woman','man'))
    parser.add_argument('--adult',action='store_true',help='The selected sample itself is for adult mode only')
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--name')
    parser.add_argument('--strength',type=float,default=.88)
    parser.add_argument('--backup',action='store_true')
    parser.add_argument('--training',action='store_true',
                        help='Also back up or verify the private set of original training crops and masks')
    args = parser.parse_args()
    if args.training and not ((args.sample and args.backup) or args.restore):
        parser.error('Для выборки используйте --sample с --backup или --restore.')
    if not args.sample and (args.cast or args.adult):
        parser.error('--cast и --adult применяются только с --sample.')
    with local_gpu_job(ROOT):
        if args.restore:
            if args.name or args.dataset or args.weights:
                parser.error('Для восстановления нужен только каталог профиля.')
            entry = profiles.restore(ROOT,args.restore)
        else:
            if not (args.name and args.dataset and args.weights):
                parser.error('Укажите --name, --dataset и --weights.')
            if args.sample is not None:
                if not args.cast:
                    parser.error('Для образца из манги укажите --cast woman или --cast man.')
                from mip import atelier_learned
                entry = atelier_learned.register(ROOT,args.dataset,args.weights,args.sample,args.name,
                                                 args.cast,args.strength,adult=args.adult)
            else:
                entry = profiles.register(ROOT,args.portrait,args.dataset,args.weights,args.name,args.strength)
        print(entry['id'],entry['name'],entry['anchor'],entry['steps'],entry['samples'])
        if args.training:
            from mip import atelier_learned
            if args.restore:
                print(atelier_learned.verify_training(ROOT,entry,args.restore))
            else:
                print(atelier_learned.backup_training(ROOT,entry,args.dataset))
        if args.backup:
            print(profiles.backup(ROOT,entry))


if __name__=='__main__':
    main()
