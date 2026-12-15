"""One-time import of the validated identity control, with explicit provenance."""
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import time
import torch
import pipeline as p
from .model import convert_state


def promote():
    name='ttm_r2_full';source=p.ROOT/'filter_search/results/identity_seed42'
    result=json.loads((source/'result.json').read_text(encoding='utf-8'))
    protocol=json.loads((p.ROOT/'filter_search/protocol.json').read_text(encoding='utf-8'))
    content=(source/'state.pt').read_bytes()
    if result['alpha']!=1 or result['best_epoch']!=9 or hashlib.sha256(content).hexdigest()!=result['state_sha256']:
        raise ValueError('Ожидался проверенный контроль без сглаживания, seed 42, эпоха 9.')
    if p.csv_digest(p.DATA/'traffic_delays.csv')!=protocol['dataset_sha256_lf']:
        raise ValueError('Набор данных изменился.')
    model=p.create_forecaster(name,pretrained=False)
    state=torch.load(source/'state.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(convert_state(state),strict=True);model.eval()
    config=p.configuration(name)
    run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-full-raw-views'
    directory=p.ROOT/'results'/name/'runs'/run
    history=json.loads((source/'history.json').read_text(encoding='utf-8'))
    metric=result['validation']
    sources=['pipeline.py','ttm_full_runtime/model.py','ttm_full_runtime/rules.py','ttm_full_runtime/training.py','ttm_full_runtime/promote.py']
    metadata=dict(artifact_version=1,run_id=run,created_at_utc=datetime.now(timezone.utc).isoformat(),
        input=config['input'],model=config['model'],training={**config['training'],'mixed_precision':'float16','initial_state_in_history':False},
        csv_sha256_lf=p.csv_digest(p.DATA/'traffic_delays.csv'),provenance_sha256=hashlib.sha256((p.DATA/'provenance.json').read_bytes()).hexdigest(),
        best_epoch=9,validation_mse=metric['mse'],validation_accuracy=metric['correct_choice_rate'],validation_metrics=metric,
        baseline_validation=json.loads((p.ROOT/'filter_search/baseline_validation.json').read_text(encoding='utf-8')),
        artifact_origin='promoted_existing_checkpoint_without_retraining',
        training_lineage=dict(source_run='identity_seed42',source_state_sha256=result['state_sha256'],
                              original_model='shared raw/raw encoder with auxiliary head; no EMA',
                              rename_only='backbone.smooth_head -> backbone.aux_head',
                              original_protocol=protocol,training_history_sha256=hashlib.sha256((source/'history.json').read_bytes()).hexdigest()),
        train_examples=44708,validation_examples=6111,test_used_for_selection=False,
        total_parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
        training_device='cuda',cpu_threads=2,versions={k:importlib.metadata.version(k) for k in ('torch','numpy','pandas','matplotlib')},
        code=p.code_version(),source_hash_kind='runtime and import implementation; original training provenance is in training_lineage',
        source_hash_line_endings='LF',source_sha256={s:hashlib.sha256((p.ROOT/s).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for s in sources})
    p.atomic_json(directory/'training_history.json',history)
    p.save_model(model,metadata,directory/'model');p.load_model(directory/'model',name)
    from plotting import save_learning_curve
    curve=save_learning_curve(history,directory/'learning_curve.png',model_name=name)
    for src,dst in zip(p.model_paths(directory/'model'),p.model_paths(model_name=name)):
        p.atomic_bytes(dst,src.read_bytes())
    summary=dict(model_name=name,run_id=run,best_epoch=9,validation_mse=metric['mse'],validation_accuracy=metric['correct_choice_rate'],
        epochs=len(history),seconds=result['seconds'],model_directory=str(p.default_model_directory(name).resolve()),
        history=str((directory/'training_history.json').resolve()),learning_curve=str(curve),test_used_for_selection=False,
        imported_from='identity_seed42',stop_reason='ранняя остановка')
    p.atomic_json(directory/'training_summary.json',summary)
    p.atomic_json(p.ROOT/'results'/name/'latest_training.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    promote()
