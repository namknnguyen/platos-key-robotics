"""Cloud-only F6 rerun: fixed registered settings, CUDA network training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'lanes/t2_rl'))
import torch
torch.set_num_threads(1)
from prepare import prepare, LANE
from ppo import experiment, VARIANTS
torch.set_num_threads(1)


def device_check():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: CPU fallback is forbidden for this run')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                device='cuda', simulated=True, local_training=False)
    print(json.dumps(info), flush=True)
    return info


def smoke():
    import numpy as np
    from robokey.env import make_robot, play_data
    from robokey.wm import train_world_model, eval_world_model
    from robokey.pipeline import train_head, head_np
    from ppo import Policy, Batch, task_bank, collect, update, evaluate, potential
    from robokey.key import fit_key
    robot = make_robot('F6')
    data = play_data(robot, 8, 5, np.random.default_rng(20))
    model, info = train_world_model(data, robot.n, steps=2, bs=8, split=12, zw=8,
                                   streams=2, groups=robot.groups, calib_obs=data['obs'][:,0])
    assert all(p.is_cuda for p in model.parameters())
    latent=model.encode_w_np(data['obs'][:,0])
    head=train_head(latent, np.arange(8,dtype=np.float32), steps=2,bs=8,seed=20)
    assert all(p.is_cuda for p in head.parameters())
    assert np.isfinite(head_np(head,latent)).all()
    key=fit_key('procrustes',latent,latent)
    bundle=dict(model=model,own=head,transferred=head,key=key,random=key)
    for v in ('keyed','random','own'):
        assert np.isfinite(potential(data['obs'][:,0],v,bundle)).all()
    assert all(np.isfinite(x) for x in eval_world_model(model,data).values())
    torch.manual_seed(20)
    policy=Policy(robot).cuda()
    bank=task_bank(robot,32,200101)
    batch=Batch(robot,bank,5020)
    obs=batch.obs()
    _,_,rollout=collect(policy,batch,obs,np.zeros(32,dtype=np.float32),'scratch',None)
    assert all(x.is_cuda for x in rollout)
    opt=torch.optim.Adam(policy.parameters(),lr=0.0003)
    update(policy,opt,rollout)
    assert all(torch.isfinite(p).all().item() for p in policy.parameters())
    success,hit=evaluate(policy,robot,bank,6020)
    assert not (success & hit).any()
    (ROOT/'smoke.json').write_text(json.dumps(dict(status='passed',phase='pilot smoke only',seed=20,
         world_model_steps=2,head_steps=2,ppo_updates=1,all_networks_cuda=True,checks='finite outputs, CUDA tensors, PPO rollout/update/evaluation'),indent=2)+'\n')
    print('CUDA SMOKE PASSED (pilot seed 20; not an experimental result)',flush=True)


def worker(seed):
    info=device_check()
    protocol=json.loads((LANE/'protocol.json').read_text())
    if seed not in protocol['seeds']: raise ValueError('Unregistered seed')
    os.environ['T2_SOURCE_COMMIT']=json.loads((ROOT/'provenance.json').read_text())['source_commit']
    run,accepted=prepare(seed,'F6')
    result=dict(seed=seed,target='F6',prepare_run=run.name,accepted=accepted,device=info)
    if accepted:
        ppo_run=experiment(seed,'F6',protocol['updates'],protocol['learning_rate'],list(VARIANTS),run.name)
        result['ppo_run']=ppo_run.name
    (ROOT/f'seed_{seed}_complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('SEED COMPLETE',json.dumps(result),flush=True)


def launch():
    hardware=device_check()
    (ROOT/'hardware.json').write_text(json.dumps(hardware,indent=2)+'\n')
    logs=ROOT/'logs'; logs.mkdir(exist_ok=True)
    procs=[]
    for seed in (21,22,23):
        stream=(logs/f'seed_{seed}.log').open('w')
        env=dict(os.environ, OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TZ='Australia/Sydney',PYTHONUNBUFFERED='1')
        proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--seed',str(seed)],stdout=stream,stderr=subprocess.STDOUT,env=env)
        procs.append((seed,proc,stream))
    (ROOT/'job.json').write_text(json.dumps(dict(started_unix=time.time(),pids={str(s):p.pid for s,p,_ in procs},seeds=[21,22,23],target='F6',device='cuda',phase='gpu_rerun'),indent=2)+'\n')
    failures=[]
    for seed,proc,stream in procs:
        rc=proc.wait();stream.close()
        print('WORKER EXIT',seed,rc,flush=True)
        if rc: failures.append(dict(seed=seed,returncode=rc))
    (ROOT/'job_complete.json').write_text(json.dumps(dict(finished_unix=time.time(),failures=failures),indent=2)+'\n')
    if failures: raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.smoke: device_check();smoke()
    elif args.seed is not None: worker(args.seed)
    else: launch()
