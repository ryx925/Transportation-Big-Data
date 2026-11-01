"""Check the selected interpreter and real CPU/CUDA training capability."""
import argparse
import importlib.util
import json
import platform
import sys
import time
import torch
from .model import QNetwork


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batches',type=int,default=30)
    args=parser.parse_args()
    torch.set_num_threads(1)
    info=dict(python=sys.executable,python_version=platform.python_version(),
              torch=str(torch.__version__),torch_cuda=torch.version.cuda,
              cuda_available=torch.cuda.is_available(),
              pillow_available=importlib.util.find_spec('PIL') is not None)
    if torch.cuda.is_available():
        info['gpu']=torch.cuda.get_device_name(0)
        info['gpu_memory_gb']=torch.cuda.get_device_properties(0).total_memory/1024**3
    if args.device=='cuda' and not info['cuda_available']:
        print(json.dumps(info,indent=2))
        raise RuntimeError('CUDA is not usable in this interpreter')
    device=torch.device(args.device)
    net=QNetwork((20,20)).to(device)
    target=QNetwork((20,20)).to(device)
    target.load_state_dict(net.state_dict())
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
    state=torch.rand(128,3,20,20,device=device)
    next_state=torch.rand_like(state)
    actions=torch.arange(128,device=device)%4
    def batch():
        predicted=net(state).gather(1,actions[:,None]).squeeze(1)
        with torch.no_grad():
            expected=1.+.9*target(next_state).max(1).values
        loss=(predicted-expected).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return loss
    for _ in range(10):
        batch()
    if device.type=='cuda':
        torch.cuda.synchronize()
    started=time.perf_counter()
    for _ in range(args.batches):
        loss=batch()
    if device.type=='cuda':
        torch.cuda.synchronize()
    info.update(device=str(device),parameter_count=sum(p.numel() for p in net.parameters()),
                batch_seconds=(time.perf_counter()-started)/args.batches,
                loss_finite=bool(torch.isfinite(loss).item()))
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
