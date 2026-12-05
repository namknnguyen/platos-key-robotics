"""Re-evaluate saved GPU policy exports against final held-out episode rows."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'lanes/t2_rl'))
import torch
torch.set_num_threads(1)
from ppo import Policy,task_bank,evaluate
from robokey.env import make_robot
torch.set_num_threads(1)
assert torch.cuda.is_available(), 'GPU-only verification'
verified=[]
for seed in (21,22,23):
    done=json.loads((ROOT/f'seed_{seed}_complete.json').read_text())
    if not done['accepted']:continue
    run=ROOT/'lanes/t2_rl/runs'/done['ppo_run']
    robot=make_robot('F6');bank=task_bank(robot,128,seed*10000+201)
    for variant in ('scratch','keyed','random','own'):
        blob=torch.load(run/f'policy_{variant}.pt',map_location='cuda',weights_only=False)
        assert blob['env_steps']==131072 and blob['seed']==seed and blob['variant']==variant
        policy=Policy(robot).cuda();policy.load_state_dict(blob['policy']);policy.eval()
        assert all(p.is_cuda and torch.isfinite(p).all().item() for p in policy.parameters())
        success,hit=evaluate(policy,robot,bank,seed+6000)
        with (run/'csv'/f'episodes_{variant}.csv').open(newline='') as f:
            rows=[r for r in csv.DictReader(f) if int(r['env_steps'])==131072]
        rows.sort(key=lambda r:int(r['episode']))
        assert success.tolist()==[r['success']=='True' for r in rows]
        assert hit.tolist()==[r['hazard_hit']=='True' for r in rows]
        verified.append(dict(seed=seed,variant=variant,policy=str((run/f'policy_{variant}.pt').relative_to(ROOT)),episodes=128,matched=True))
(ROOT/'analysis/policy_export_verification.json').write_text(json.dumps(verified,indent=2)+'\n')
print(f'Verified {len(verified)} saved GPU policies against their final per-episode evaluations.')
