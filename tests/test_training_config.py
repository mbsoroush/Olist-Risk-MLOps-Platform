import pytest

from olist_risk.training.config import DEFAULT_MODELS, MODEL_KINDS, TrainConfig, TrainingError


def test_defaults_train_every_model_and_register_the_champion():
    cfg = TrainConfig()
    assert cfg.models == DEFAULT_MODELS == ("baseline", "lightgbm")
    assert set(DEFAULT_MODELS) <= set(MODEL_KINDS)
    assert cfg.register is True
    assert cfg.champion_metric == "backtest_lift_mean"
    assert (cfg.min_test_lift, cfg.min_test_roc_auc) == (1.2, 0.55)
    assert cfg.beta == 2.0


def test_unknown_models_are_rejected():
    with pytest.raises(ValueError, match="models must be"):
        TrainConfig(models=("baseline", "magic"))
    with pytest.raises(ValueError, match="models must be"):
        TrainConfig(models=())


def test_invalid_beta_and_fractions_are_rejected():
    with pytest.raises(ValueError, match="beta"):
        TrainConfig(beta=0)
    with pytest.raises(ValueError, match="top_fractions"):
        TrainConfig(top_fractions=(0.1, 1.5))


def test_lightgbm_defaults_use_average_precision_for_early_stopping():
    assert TrainConfig().lgbm_params["metric"] == "average_precision"


def test_configs_do_not_share_the_params_dict():
    first, second = TrainConfig(), TrainConfig()
    first.lgbm_params["num_leaves"] = 3
    assert second.lgbm_params["num_leaves"] == 31


def test_training_error_is_a_runtime_error():
    assert issubclass(TrainingError, RuntimeError)
