"""Freeze validation-selected checkpoint and evaluate untouched test scenarios."""
import json
import shutil
import hashlib
import torch
from adapter import ROOT, CorridorEnv
from run import CustomDQN, evaluate, write_json

if __name__ == '__main__':
    torch.set_num_threads(2)
    run = ROOT.parent / 'runs/paper_land_seed1234_resume001'
    out = ROOT.parent / 'results/final_20261031'
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / 'selected_model.zip'
    shutil.copy2(run / 'best_model.zip', model_path)
    shutil.copy2(run / 'best_validation.json', out / 'selection_validation.json')
    write_json(out / 'evaluation_status.json', {'status':'evaluating_test','episodes':1000,
        'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest()})
    env = CorridorEnv(split='validation')
    model = CustomDQN.load(model_path, env=env, device='cuda')
    summary, records = evaluate(model, 'test', 'land', deterministic=True)
    write_json(out / 'test_summary.json', summary)
    write_json(out / 'test_episodes.json', records)
    write_json(out / 'evaluation_status.json', {'status':'complete','episodes':len(records)})
    env.close()
    print(json.dumps(summary), flush=True)
