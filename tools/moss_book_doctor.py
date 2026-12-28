"""Verify the frozen, portable MOSS runtime before scanning a book. Studio subprocess."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,local_gpu_job
from mip import cloth_contracts as rules
from moss_guided_render import prompt_source,moss_prompts,torch,read,require
from moss_author_freeze import verify_pack
from moss_cloth_maps import load_head


def check(dest):
    torch.set_num_threads(4)
    require(torch.cuda.is_available(),'PyTorch does not see a CUDA device')
    with local_gpu_job(ROOT):
        rules.portable(dest)
        card=verify_pack(dest)
        with prompt_source(dest,True):
            key=moss_prompts.key_for(ROOT,torch)
            text=moss_prompts.read_cache(ROOT/'Logs/moss-prompts',key,torch)
            require(text and text[1]['sha256']==read(dest/'cache/cache.json')['text']['sha256'],
                    'Missing portable text data')
        load_head(dest/'material')
        print('MOSS profile verified',card['proof']['sha256'][:12],torch.cuda.get_device_name(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path)
    args=parser.parse_args()
    check(local(ROOT/'models/moss-author',args.profile))
