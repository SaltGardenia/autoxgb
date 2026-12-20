"""Stage validation in the model registry."""

import pytest

from autoxgb.mlops.model_registry import ModelRegistry, STAGES


def make_registry(tmp_path):
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model")
    return ModelRegistry(tmp_path, "credit"), model


def test_register_rejects_unknown_stage_before_writing(tmp_path):
    registry, model = make_registry(tmp_path)

    with pytest.raises(ValueError) as error:
        registry.register_model(model, stage="prod")

    message = str(error.value)
    assert "'prod'" in message
    assert all(stage in message for stage in STAGES)
    assert registry.get_model(version="v1") is None
    assert not (tmp_path / "credit" / "v1").exists()
    assert registry.metadata["next_version"] == 1


def test_promote_rejects_unknown_stage_and_keeps_the_version(tmp_path):
    registry, model = make_registry(tmp_path)
    version = registry.register_model(model)

    with pytest.raises(ValueError, match="Production"):
        registry.promote_model(version, "Production")

    assert registry.get_model(version=version)["stage"] == "development"


def test_every_valid_stage_is_accepted(tmp_path):
    registry, model = make_registry(tmp_path)

    for stage in STAGES:
        version = registry.register_model(model, stage=stage)
        assert registry.get_model(version=version)["stage"] == stage

    version = registry.register_model(model)
    for stage in STAGES:
        assert registry.promote_model(version, stage)
        assert registry.get_model(version=version)["stage"] == stage
