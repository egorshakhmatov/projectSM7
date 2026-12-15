"""Production identity model must use raw data, preserve weights and train without test."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from learning_curves import load_curve,learning_curves_figure
from ttm.calendar_features import calendar_tensor
from ttm_full_runtime.model import expand_calendar
from ttm.long_history import LongHistoryTTM
from ttm_full_runtime.training import initial_model,train_full
from ttm_full_runtime.rules import SELECTION


class RuntimeChecks(unittest.TestCase):
    def test_raw_model_matches_measured_two_raw_views(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        new=p.create_forecaster('ttm_r2_full',pretrained=False).eval()
        with torch.no_grad():
            new.backbone.aux_head.weight.normal_(std=.0001)
        x=torch.rand(2,1536,3);c=calendar_tensor(['2025-01-01T08:00:00-06:00']*2)
        with torch.inference_mode():
            # Independent reference: explicitly encode the old 2B raw/raw batch.
            encoded=LongHistoryTTM.encode(new.backbone,torch.cat((x,x),dim=0))
            raw,second=encoded.chunk(2,dim=0)
            base=LongHistoryTTM.forecast_encoded(new.backbone,raw)
            reference=(base+new.backbone.aux_head(second).squeeze(-1)).clamp_min(0)
            reference=(reference+new.calendar(expand_calendar(c))).clamp_min(0)
            with patch.object(new.backbone.encoder,'forward',wraps=new.backbone.encoder.forward) as encode:
                result=new(x,c)
            self.assertEqual(encode.call_args.args[0].shape[0],len(x))
        torch.testing.assert_close(result,reference,rtol=1e-6,atol=1e-7)
        new.train()
        with patch.object(new.backbone.encoder,'forward',wraps=new.backbone.encoder.forward) as encode:
            new(x,c)
        self.assertEqual(encode.call_args.args[0].shape[0],2*len(x))
        self.assertEqual(p.configuration('ttm_r2_full')['model']['preprocessing'],'none')
        with self.assertRaises(ValueError):
            new(torch.rand(2,1535,3),c)

    def test_bootstrap_is_offline_and_missing_extra_head_is_zero(self):
        with patch.object(p,'model_paths',return_value=(Path('missing_model_xyz.pt'),Path('missing_meta_xyz.json'))), \
             patch('ttm.long_history.checkpoint_file',side_effect=AssertionError('Network')):
            model,lineage=initial_model()
        self.assertEqual(lineage['kind'],'pinned_parent')
        self.assertEqual(model.backbone.aux_head.weight.count_nonzero().item(),0)

    def test_continuation_requests_only_train_validation_and_selects_accuracy(self):
        from ttm_full_runtime import training
        torch.set_num_threads(2)
        config=p.configuration('ttm_r2_full');config=copy.deepcopy(config)
        config['training'].update(batch_size=2,max_epochs=2,min_epochs=1)
        x=np.ones((2,1536,3),dtype=np.float32)*.2;y=[[.1,.2,.3]]*2;t=['2025-01-01T00:00:00-06:00']*2
        def metric(acc,mse):
            return dict(correct_choice_rate=acc,mse=mse,mean_mae_seconds=5.,mean_extra_delay_minutes=.02)
        initial=p.create_forecaster('ttm_r2_full',pretrained=False)
        with tempfile.TemporaryDirectory() as folder,patch.object(p,'configuration',return_value=config), \
             patch.object(p,'load_split',return_value=(x,y,t)) as loader, \
             patch.object(training,'initial_model',return_value=(initial,dict(kind='fixture'))), \
             patch.object(training,'measure',side_effect=[metric(.4,.1),metric(.4,.1),metric(.7,.12),metric(.6,.05)]), \
             patch('torch.cuda.is_available',return_value=False):
            result=train_full(output_directory=folder)
            self.assertEqual(result['best_epoch'],1)
            self.assertEqual([call.args[0] for call in loader.call_args_list],['train','validation'])
            restored,meta=p.load_model(folder,'ttm_r2_full')
            self.assertEqual(meta['training']['checkpoint_selection'],SELECTION)
            self.assertEqual(meta['best_epoch'],1)
            rows=json.loads(Path(result['history']).read_text())
            self.assertEqual([r['epoch'] for r in rows],[0,1,2])

    def test_curves_accept_initial_weights_as_best_and_do_not_label_mse_minimum(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);models=root/'models/ttm_r2_full';run=root/'results/ttm_r2_full/runs/check'
            models.mkdir(parents=True);run.mkdir(parents=True)
            rows=[dict(epoch=i,train_mse=.1-i*.01,validation_mse=.1-i*.02,
                       validation_accuracy=.7-i*.01,validation_regret_seconds=1.,eligible=True) for i in range(3)]
            (models/'best.pt').write_bytes(b'fixture')
            (models/'metadata.json').write_text(json.dumps(dict(run_id='check',best_epoch=0,validation_mse=.1,
                training=dict(checkpoint_selection=SELECTION,max_epochs=2,early_stopping_patience=3))))
            (run/'training_history.json').write_text(json.dumps(rows))
            curve=load_curve('ttm_r2_full',root)
            self.assertEqual(curve.best_epoch,0)
            self.assertEqual(curve.selection,'accuracy')
            fig=learning_curves_figure({'ttm_r2_full':curve})
            axis=next(ax for ax in fig.axes if ax.get_title(loc='left')=='TTM-A R2 Full')
            self.assertLess(axis.get_xlim()[0],0)
            self.assertNotIn('минимум',axis.get_title(loc='right'))


if __name__=='__main__':
    unittest.main()
