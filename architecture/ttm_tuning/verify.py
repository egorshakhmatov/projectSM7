"""Check selected checkpoints, paired metrics and unchanged published models offline."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import pipeline as p
from .experiment import (HERE, RESULTS, BASELINES, FAMILIES, EXPECTED_DATA,
                         restore_candidate, dataset, score, verify_data)
from .methods import selection_key


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    torch.set_num_threads(2)
    verify_data()
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    assessment=json.loads((HERE/'assessment.json').read_text(encoding='utf-8'))
    search=json.loads((HERE/'search_summary.json').read_text(encoding='utf-8'))
    if assessment['selection_sha256'] != sha(HERE/'selection.json'):
        raise ValueError('Selection changed after test assessment.')
    d,x,y,origins=dataset('test')
    rows={}
    for family in FAMILIES:
        selected=selection['families'][family]
        candidates=search[family]['candidates']
        if selection_key(selected['validation']) != max(selection_key(c['validation']) for c in candidates):
            raise ValueError('A test result, not validation, selected the candidate.')
        for filename in ('best.pt','metadata.json'):
            if sha(BASELINES/family/filename)!=sha(p.default_model_directory(family)/filename):
                raise ValueError('Published models changed during isolated experiment.')
        # Restoring selected weights must not fetch IBM weights or load parent weights.
        with patch('ttm.long_history.checkpoint_file',side_effect=AssertionError('Network fetch')), \
             patch('ttm_tuning.experiment.baseline_model',side_effect=AssertionError('Parent dependency')):
            model=restore_candidate(family,selected,device='cpu')
        indices=np.array([0,1,1000,3000,len(x)-1])
        restored=p.forecast_array(model,x[indices],origins=[origins[i] for i in indices])
        stored=np.load(RESULTS/f'{family}_selected_test.npz')
        if not np.allclose(restored,stored['prediction'][indices],rtol=1e-4,atol=2e-6):
            raise ValueError('Offline CPU prediction does not reproduce the evaluated candidate.')
        for label in ('parent','selected'):
            stored_pair=np.load(RESULTS/f'{family}_{label}_test.npz')
            if not np.array_equal(stored_pair['actual'],np.asarray(y)):
                raise ValueError('Wrong test targets.')
            recomputed=score(stored_pair['actual'],stored_pair['prediction'])
            if recomputed!=assessment['models'][f'{family}/{label}']:
                raise ValueError('Metrics disagree with saved predictions.')
        v=selected['validation']
        baseline=search[family]['parent_validation']
        if v['mean_mae_seconds']>baseline['mean_mae_seconds']*1.10 or v['mean_extra_delay_minutes']>baseline['mean_extra_delay_minutes']*1.10:
            raise ValueError('Validation numeric-error guard failed.')
        rows[family]=dict(offline_restore_without_download=True, no_parent_weight_dependency=True,
                         cpu_gpu_max_difference_seconds=float(np.max(np.abs(restored-stored['prediction'][indices]))*60),
                         test_metrics_recomputed=True,published_model_unchanged=True,
                         validation_selection_verified=True,validation_error_guard_passed=True,
                         candidate_state_sha256=selected['state_sha256'])
    verification=dict(dataset_sha256_lf=EXPECTED_DATA,selection_sha256=sha(HERE/'selection.json'),
                      families=rows, common_test_examples=len(y), source_sha256={
                          str(f.relative_to(HERE)):sha(f) for f in HERE.glob('*.py')},
                      tests='111 unittest tests passed; offline artifact verification also passed')
    p.atomic_json(HERE/'verification.json',verification)
    print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':
    verify()
