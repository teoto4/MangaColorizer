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
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--name')
    parser.add_argument('--strength',type=float,default=.88)
    parser.add_argument('--backup',action='store_true')
    args = parser.parse_args()
    with local_gpu_job(ROOT):
        if args.restore:
            if args.name or args.dataset or args.weights:
                parser.error('Для восстановления нужен только каталог профиля.')
            entry = profiles.restore(ROOT,args.restore)
        else:
            if not (args.name and args.dataset and args.weights):
                parser.error('Укажите --name, --dataset и --weights.')
            entry = profiles.register(ROOT,args.portrait,args.dataset,args.weights,args.name,args.strength)
        print(entry['id'],entry['name'],entry['anchor'],entry['steps'],entry['samples'])
        if args.backup:
            print(profiles.backup(ROOT,entry))


if __name__=='__main__':
    main()
