"""Training settings and selection are independent of research folders."""
import torch

SELECTION='validation_accuracy_regret_mse_guard_v1'
TRAINING=dict(batch_size=128,max_epochs=12,min_epochs=5,early_stopping_patience=3,
              learning_rate=.00002,head_learning_rate=.0005,loss='MSEPlusChoice',optimizer='Adam',
              choice_weight=.02,temperature_minutes=.10,gradient_clip_norm=1.,maximum_error_multiplier=1.10,
              checkpoint_selection=SELECTION,initialization='resume_active_or_pinned_parent')
MODEL=dict(readout='shared_raw_views_v1',calendar_head='civil_interactions_133_v1',preprocessing='none')


def objective(prediction,actual):
    prediction,actual=prediction.float(),actual.float()
    best=actual==actual.min(1,keepdim=True).values
    target=best.float()/best.sum(1,keepdim=True)
    choice=-(target*torch.log_softmax(-prediction/TRAINING['temperature_minutes'],dim=1)).sum(1).mean()
    return (prediction-actual).square().mean()+TRAINING['choice_weight']*choice


def rank(metric):
    return (metric['correct_choice_rate'],-metric['mean_extra_delay_minutes'],-metric['mse'])


def eligible(metric,baseline):
    return (metric['mean_mae_seconds']<=baseline['mean_mae_seconds']*TRAINING['maximum_error_multiplier'] and
            metric['mean_extra_delay_minutes']<=baseline['mean_extra_delay_minutes']*TRAINING['maximum_error_multiplier'])
