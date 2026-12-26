"""One local Anima adaptation. Only the low-rank updates are trainable."""
import argparse
import hashlib
import json
import os
import sys
import random
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mip import training_replay as replay

if __name__=='__main__' and '--repeatable' in sys.argv:
    # Must be set before the first CUDA context, in this child only.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = replay.WORKSPACE

from studio_anima import MODELS, comfy, pixels, torch
from safetensors.torch import save_file
from torch import nn
import torch.nn.functional as F

DTYPE = torch.bfloat16
BASE = MODELS / 'diffusion_models/anima-base-v1.0.safetensors'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class LowRank(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        out_size, in_size = layer.weight.shape
        self.down = nn.Linear(in_size, rank, bias=False, device='cuda')
        self.up = nn.Linear(rank, out_size, bias=False, device='cuda')
        nn.init.zeros_(self.up.weight)

    def update(self, module, args, output):
        down = F.linear(args[0].to(DTYPE), self.down.weight.to(DTYPE))
        return output + F.linear(down, self.up.weight.to(DTYPE)).to(output.dtype)


def attach(net, rank):
    modules = {}
    for name, layer in net.named_modules():
        if not name.startswith('blocks.') or not name.endswith(
                ('q_proj', 'k_proj', 'v_proj', 'output_proj', 'mlp.layer1', 'mlp.layer2')):
            continue
        adapter = LowRank(layer, rank)
        modules['lora_unet_' + name.replace('.', '_')] = adapter
        layer.register_forward_hook(adapter.update)
    if not modules:
        raise RuntimeError('No Anima blocks matched')
    return nn.ModuleDict(modules)


def checkpoint(folder, modules, metadata, step):
    weights = {}
    for key, module in modules.items():
        weights[key + '.lora_down.weight'] = module.down.weight.detach().half().cpu().contiguous()
        weights[key + '.lora_up.weight'] = module.up.weight.detach().half().cpu().contiguous()
        weights[key + '.alpha'] = torch.tensor(float(module.up.in_features))
    target = folder / f'step-{step:04d}.safetensors'
    temp = target.with_suffix('.partial')
    proof = {**metadata,'steps':str(step)}
    save_file(weights,temp,metadata=proof)
    if proof.get('replay')==replay.VERSION:
        replay.order_header(temp,proof)
        from safetensors import safe_open
        with safe_open(str(temp),framework='pt',device='cpu') as src:
            if src.metadata()!=proof or set(src.keys())!=set(weights):
                raise ValueError('Не удалось проверить сохранённые веса.')
    temp.rename(target)
    print('Saved', target, sha(target), flush=True)


@torch.no_grad()
def cache(patcher, folder, samples):
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(MODELS / 'vae/qwen_image_vae.safetensors')))
    vae.throw_exception_if_invalid()
    clip = comfy.sd.load_clip([str(MODELS / 'text_encoders/qwen_3_06b_base.safetensors')])
    prepared = []
    captions = {}
    for item in samples:
        path = folder / item['image']
        if sha(path) != item['sha256']:
            raise ValueError(f'Sample changed: {path.name}')
        x = vae.encode(pixels(path))
        if x.ndim == 4:
            x = x.unsqueeze(2)
        clean = patcher.model.process_latent_in(x.float()).to('cuda', DTYPE)
        caption = item['caption']
        if caption not in captions:
            cond, extra = clip.encode_from_tokens_scheduled(clip.tokenize(caption))[0]
            captions[caption] = (cond, extra)
        mask = torch.ones_like(clean[:, :1])
        if item.get('mask'):
            source = folder / item['mask']
            if sha(source) != item['mask_sha256']:
                raise ValueError('Mask changed')
            m = pixels(source)[...,0].unsqueeze(1)
            mask = F.interpolate(m.float(), clean.shape[-2:], mode='area').unsqueeze(2).cuda()
            if mask.mean().item() < .05:
                raise ValueError('Empty training region')
        prepared.append((clean, caption, mask))
    del clip, vae
    comfy.model_management.unload_all_models()
    comfy.model_management.load_models_gpu([patcher], force_full_load=True)
    net = patcher.model.diffusion_model
    for caption, (cond, extra) in captions.items():
        ids = extra['t5xxl_ids'][None].cuda()
        weights = extra['t5xxl_weights'][None,:,None].to('cuda', DTYPE)
        captions[caption] = net.preprocess_text_embeds(cond.to('cuda', DTYPE), ids, weights)
    return [(x,captions[c],mask) for x,c,mask in prepared]


def train(args):
    # The fused inference kernel has no backward pass. Use the same library's
    # differentiable implementation in this dedicated training process.
    from comfy_kitchen.backends.eager.rope import rms_rope_split_half
    comfy.quant_ops.ck.rms_rope_split_half = rms_rope_split_half
    comfy.model_management.in_training = True
    if args.repeatable:
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=replay.WORKSPACE:
            raise RuntimeError('Для повторения запустите отдельный процесс с --repeatable.')
        replay.configure(torch)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    data = json.loads(args.dataset.read_text('utf-8-sig'))
    if data['kind'] not in ('style','character') or not data['samples']:
        raise ValueError('Expected one style or character dataset')
    holdout = set(data['holdout'])
    if any(item['page_sha256'] in holdout for item in data['samples']):
        raise ValueError('Evaluation page leaked into training')
    if not (1 <= args.steps <= 5000 and 1 <= args.rank <= 64 and 0 < args.lr <= .002 and args.save_every > 0):
        raise ValueError('Invalid training parameters')
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(dataset=sha(args.dataset), base=sha(BASE), kind=data['kind'], trigger=data['trigger'],
                    trainer=sha(Path(__file__)), rank=str(args.rank), lr=str(args.lr), seed=str(args.seed))
    if args.repeatable:
        metadata.update(replay=replay.VERSION,replay_sha=sha(Path(replay.__file__)),
                        torch=str(torch.__version__),cuda=str(torch.version.cuda),
                        gpu=torch.cuda.get_device_name(0),python=sys.version.split()[0])
    (args.output/'recipe.json').write_text(json.dumps({**metadata,'steps':args.steps,
        'save_every':args.save_every,'torch':torch.__version__,'samples':len(data['samples'])}, indent=2))
    print('Preparing', metadata, flush=True)
    patcher = comfy.sd.load_diffusion_model(str(BASE), model_options={'dtype':DTYPE})
    net = patcher.model.diffusion_model
    net.requires_grad_(False)
    net.eval()
    samples = cache(patcher, args.dataset.parent, data['samples'])
    modules = attach(net, args.rank)
    optimizer = torch.optim.AdamW(modules.parameters(), lr=args.lr, weight_decay=.01, fused=True)
    print('Prepared',len(samples),'samples, layers',len(modules),'parameters',sum(x.numel() for x in modules.parameters()),flush=True)
    order = []
    start = time.monotonic()
    with (args.output/'loss.jsonl').open('x') as history:
        for step in range(1,args.steps+1):
            if not order:
                order = list(range(len(samples)))
                rng.shuffle(order)
            index = order.pop()
            x,context,mask = samples[index]
            noise = torch.randn_like(x)
            t = torch.randn((1,), device='cuda').sigmoid().clamp(.03,.97)
            noisy = torch.lerp(x, noise, t.to(DTYPE))
            optimizer.zero_grad(set_to_none=True)
            prediction = net(noisy, t, context)
            residual = prediction.float() - (noise.float() - x.float())
            loss = (residual.square()*mask).mean()/mask.mean()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(modules.parameters(), 1., error_if_nonfinite=True)
            if step == 1 and norm.item() == 0:
                raise RuntimeError('No gradients')
            optimizer.step()
            elapsed = time.monotonic()-start
            log = dict(step=step, sample=index, loss=loss.item(), norm=norm.item(), t=t.item(),
                       seconds=round(elapsed,2), peak_mib=torch.cuda.max_memory_allocated()//2**20)
            print(json.dumps(log), file=history, flush=True)
            if step==1 or step%10==0 or step==args.steps:
                print(log, flush=True)
            if step%args.save_every==0 or step==args.steps:
                checkpoint(args.output, modules, metadata, step)
            if (args.output/'stop').exists():
                if step%args.save_every and step!=args.steps:
                    checkpoint(args.output, modules, metadata, step)
                break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--repeatable',action='store_true',help='Strict replay on this runtime and GPU')
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--save-every',type=int,default=80)
    parser.add_argument('--seed',type=int,default=1973)
    parser.add_argument('--rank',type=int,default=8)
    parser.add_argument('--lr',type=float,default=6e-5)
    train(parser.parse_args())
