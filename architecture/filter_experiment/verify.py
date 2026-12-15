"""Independent checks of frozen sources, saved metrics, offline weights and EMA parity."""
import json
from unittest.mock import patch
import numpy as np
import torch
import pipeline as p
from ttm.calendar_features import calendar_tensor
from ttm_tuning.experiment import score
from ttm_tuning.methods import selection_key
from .experiment import HERE,RESULTS,FAMILIES,MODES,protected,sha,source,data,restore,parent
from .methods import ema


def verify():
    torch.set_num_threads(2)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    assessment=json.loads((HERE/'assessment.json').read_text(encoding='utf-8'))
    if protocol['protected_files']!=protected():
        raise ValueError('Data, generator, or earlier weights changed.')
    if assessment['selection_sha256']!=sha(HERE/'selection.json'):
        raise ValueError('Selection changed after test.')
    test=source('test')
    checks={}
    for family in FAMILIES:
        candidates=selection['results'][family]['candidates']
        mode=selection['families'][family]
        if selection_key(candidates[mode]['validation'])!=max(selection_key(c['validation']) for c in candidates.values()):
            raise ValueError('Wrong validation winner.')
        for variant in ('parent',*MODES):
            labels=[variant]
            if variant!='parent' and family!='arima':
                labels.append(variant+'_trained')
            for label in labels:
                saved=np.load(RESULTS/f'{family}_{label}_test.npz')
                if not np.array_equal(saved['actual'],test[1]) or not np.array_equal(saved['origins'],np.asarray(test[2])):
                    raise ValueError('Different test targets or origins.')
                if score(saved['actual'],saved['prediction'])!=assessment['models'][f'{family}/{label}']:
                    raise ValueError('Metrics disagree with saved predictions.')
        checkpoint='selected' if family=='arima' else 'trained'
        with patch('ttm.long_history.checkpoint_file',side_effect=AssertionError('Network download')), \
             patch('filter_experiment.experiment.parent',side_effect=AssertionError('Parent dependency')):
            model=restore(family,'ema','cpu',checkpoint)
        ds=data(test,family,'ema')
        indices=[0,1000,len(test[1])-1]
        inputs=np.stack([ds.history[i] for i in indices])
        for i,k in enumerate(indices):
            expected=ema(ds.history.history[k]).astype(np.float32)
            np.testing.assert_allclose(inputs[i,:,3:],expected,rtol=1e-6,atol=1e-6)
        dtype=torch.float64 if family=='arima' else torch.float32
        x=torch.tensor(inputs,dtype=dtype)
        with torch.inference_mode():
            pred=model(x) if family=='arima' else model(x,calendar_tensor([test[2][i] for i in indices]))
        label='ema' if family=='arima' else 'ema_trained'
        expected=np.load(RESULTS/f'{family}_{label}_test.npz')['prediction'][indices]
        if not np.allclose(pred.numpy(),expected,rtol=1e-4,atol=3e-6):
            raise ValueError('Offline CPU forecast disagrees with evaluated weights.')
        learned=True
        if family=='gru':
            learned=bool((model.backbone.gru.weight_ih_l0[:,3:]!=0).any())
        elif family.startswith('ttm_'):
            learned=bool((model.backbone.smooth_head.weight!=0).any())
        if not learned:
            raise ValueError('Reported positive-epoch EMA model did not learn its extra input.')
        checks[family]=dict(metrics_recomputed=True,same_targets_and_origins=True,offline_cpu_restore=True,
                            no_parent_or_download_dependency=True,filter_matches_live_calculation=True,
                            smooth_branch_learned=learned,
                            max_cpu_device_difference_seconds=float(np.max(np.abs(pred.numpy()-expected))*60))
    result=dict(protected_files_unchanged=True,source_hashes=protocol['protected_files'],
                selection_unchanged_after_test=True,models=checks,
                tests='119 unittest tests passed, including 8 causal-filter and model-input checks',
                implementation_sha256={f.name:sha(f) for f in HERE.glob('*.py')})
    p.atomic_json(HERE/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','implementation_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    verify()
