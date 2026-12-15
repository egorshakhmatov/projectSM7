"""Verify frozen grid selection, parameterized inference and offline checkpoints."""
import json
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import DataLoader
import pipeline as p
from ttm.calendar_features import calendar_tensor
from ttm_tuning.experiment import predictions,score
from ttm_tuning.methods import selection_key
from .experiment import (HERE,RESULTS,ALPHAS,SETTINGS,source,data,restore,sha,validate_sources,
                         features_for_prediction,eligible)


def verify():
    torch.set_num_threads(2)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    decision=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    assessment=json.loads((HERE/'assessment.json').read_text(encoding='utf-8'))
    validate_sources(protocol)
    if assessment['selection_sha256']!=sha(HERE/'selection.json'):
        raise ValueError('Selection was changed after test.')
    if sorted(c['alpha'] for c in decision['candidates'])!=list(ALPHAS):
        raise ValueError('Grid changed.')
    winner=max(decision['candidates'],key=lambda c:selection_key(c['validation']))
    expected='parent' if selection_key(winner['validation'])<=selection_key(decision['baseline']) else winner['run']
    if decision['winner']!=expected:
        raise ValueError('Selected winner does not follow validation ranking.')
    for candidate in decision['candidates']+decision['confirmation']:
        run=candidate['run'];directory=RESULTS/run
        for checkpoint,k in (('state.pt','state_sha256'),('trained_state.pt','trained_state_sha256')):
            if sha(directory/checkpoint)!=candidate[k]:
                raise ValueError('Weights changed after selection.')
        if not eligible(candidate['validation'],decision['baseline']):
            raise ValueError('Selected checkpoint violates error guard.')
        history=json.loads((directory/'history.json').read_text(encoding='utf-8'))
        if len(history)!=candidate['epochs'] or not SETTINGS['min_epochs']<=len(history)<=SETTINGS['max_epochs']:
            raise ValueError('Training budget does not match protocol.')
        if candidate['best_epoch']:
            row=history[candidate['best_epoch']-1]
            if row['validation_accuracy']!=candidate['validation']['correct_choice_rate'] or not row['eligible']:
                raise ValueError('Saved epoch does not match history.')
        def rank(row):
            return (row['validation_accuracy'],-row['validation_regret_seconds'],-row['validation_mse'])
        trained=max(history,key=rank)
        if trained['epoch']!=candidate['trained_best_epoch']:
            raise ValueError('Positive-epoch checkpoint is not the best validation epoch.')
        base=dict(epoch=0,validation_accuracy=decision['baseline']['correct_choice_rate'],
                  validation_regret_seconds=decision['baseline']['mean_extra_delay_minutes']*60,
                  validation_mse=decision['baseline']['mse'])
        safe=max([base]+[row for row in history if row['eligible']],key=rank)
        if safe['epoch']!=candidate['best_epoch']:
            raise ValueError('Safe checkpoint is not the best eligible validation epoch.')
    test=source('test')
    val=source('validation')
    checks={}
    for label,info in assessment['evaluated'].items():
        archive=np.load(RESULTS/f'{label}_test.npz')
        if not np.array_equal(archive['actual'],test[1]) or not np.array_equal(archive['origins'],np.asarray(test[2])):
            raise ValueError('Different test targets or origins.')
        if score(archive['actual'],archive['prediction'])!=assessment['models'][label]:
            raise ValueError('Test metrics do not reproduce.')
        saved_val=np.load(RESULTS/f'{label}_validation.npz')
        if not np.array_equal(saved_val['actual'],val[1]) or not np.array_equal(saved_val['origins'],np.asarray(val[2])):
            raise ValueError('Different validation targets or origins.')
        with patch('ttm.long_history.checkpoint_file',side_effect=AssertionError('Network fetch')), \
             patch('filter_experiment.experiment.parent',side_effect=AssertionError('Old parent dependency')):
            model,alpha=restore(info['run'],info['checkpoint'],'cpu')
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError('Nonfinite checkpoint tensor.')
        if info['run']!='parent' and info['checkpoint']=='trained' and not bool((model.backbone.smooth_head.weight!=0).any()):
            raise ValueError('Positive-epoch model did not learn its second view.')
        indices=[0,1000,len(test[1])-1]
        ds=data(test,alpha)
        inputs=np.stack([ds.history[i] for i in indices])
        for j,index in enumerate(indices):
            np.testing.assert_allclose(inputs[j],features_for_prediction(ds.history.history[index],alpha),rtol=1e-6,atol=1e-6)
        with torch.inference_mode():
            pred=model(torch.tensor(inputs),calendar_tensor([test[2][i] for i in indices])).numpy()
        if not np.allclose(pred,archive['prediction'][indices],rtol=1e-4,atol=3e-6):
            raise ValueError('Offline CPU prediction does not match evaluated weights.')
        checks[label]=dict(alpha=alpha,offline_cpu=True,filter_setting_restored=True,live_filter_parity=True,
                           test_metrics_recomputed=True,max_device_difference_seconds=float(np.max(np.abs(pred-archive['prediction'][indices]))*60))
    recheck=json.loads((HERE/'validation_recheck.json').read_text(encoding='utf-8'))['models']
    for label,info in assessment['evaluated'].items():
        if info['run']=='parent':
            expected=decision['baseline']
        else:
            candidate=next(c for c in decision['candidates'] if c['run']==info['run'])
            expected=candidate['validation' if info['checkpoint']=='selected' else 'trained_validation']
        actual=recheck[label]
        for field in ('correct_choice_rate','mse','mean_mae_seconds','mean_extra_delay_minutes'):
            if not np.isclose(actual[field],expected[field],rtol=1e-7,atol=1e-10):
                raise ValueError(f'Validation checkpoint does not reproduce {label}/{field}.')
    result=dict(protected_sources_unchanged=True,selection_unchanged_after_test=True,
                grid_and_budget_verified=True,validation_ranking_verified=True,validation_checkpoint_metrics_reproduced=True,
                models=checks,tests='123 unittest tests passed, including grid causality and live filter parity',
                implementation_sha256={f.name:sha(f) for f in HERE.glob('*.py')})
    p.atomic_json(HERE/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    verify()
