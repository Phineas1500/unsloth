from types import SimpleNamespace
import importlib

import pytest
import torch

from unsloth.models.loader_utils import get_model_name
from unsloth.models import loader as loader_module
from unsloth.registry.registry import MODEL_REGISTRY, QuantType
import unsloth.registry._qwen as qwen_registry


@pytest.mark.parametrize(
    ("official_model", "unsloth_model"),
    [
        ("Qwen/Qwen3.5-0.8B", "unsloth/Qwen3.5-0.8B"),
        ("Qwen/Qwen3.5-4B", "unsloth/Qwen3.5-4B"),
        ("Qwen/Qwen3.5-9B-Base", "unsloth/Qwen3.5-9B-Base"),
        ("Qwen/Qwen3.5-35B-A3B", "unsloth/Qwen3.5-35B-A3B"),
        ("Qwen/Qwen3.5-122B-A10B", "unsloth/Qwen3.5-122B-A10B"),
    ],
)
def test_qwen3_5_mapper_maps_official_models_for_4bit(official_model, unsloth_model):
    assert get_model_name(official_model, load_in_4bit = True).lower() == unsloth_model.lower()


@pytest.mark.parametrize(
    ("alias_model", "unsloth_model"),
    [
        (
            "unsloth/Qwen3.5-4B-unsloth-bnb-4bit",
            "unsloth/Qwen3.5-4B",
        ),
        (
            "unsloth/Qwen3.5-4B-bnb-4bit",
            "unsloth/Qwen3.5-4B",
        ),
        (
            "Qwen/Qwen3.5-4B-unsloth-bnb-4bit",
            "unsloth/Qwen3.5-4B",
        ),
        (
            "Qwen/Qwen3.5-4B-bnb-4bit",
            "unsloth/Qwen3.5-4B",
        ),
    ],
)
def test_qwen3_5_mapper_supports_compat_quant_aliases(alias_model, unsloth_model):
    assert get_model_name(alias_model, load_in_4bit = True).lower() == unsloth_model.lower()
    assert get_model_name(alias_model, load_in_4bit = False).lower() == unsloth_model.lower()


def test_qwen3_mapping_unchanged_for_existing_models():
    assert (
        get_model_name("Qwen/Qwen3-4B", load_in_4bit = True).lower()
        == "unsloth/Qwen3-4B-unsloth-bnb-4bit".lower()
    )


def test_qwen3_5_registry_entries_and_quant_types():
    MODEL_REGISTRY.clear()
    qwen_mod = importlib.reload(qwen_registry)
    qwen_mod.register_qwen_3_5_models()

    expected_entries = {
        "unsloth/Qwen3.5-4B",
        "unsloth/Qwen3.5-4B-Base",
        "unsloth/Qwen3.5-35B-A3B",
        "unsloth/Qwen3.5-35B-A3B-Base",
        "unsloth/Qwen3.5-122B-A10B",
        "unsloth/Qwen3.5-397B-A17B-GGUF",
    }
    assert expected_entries.issubset(MODEL_REGISTRY.keys())

    qwen3_5_models = [m for m in MODEL_REGISTRY.values() if m.version == "3.5"]
    assert qwen3_5_models, "Expected Qwen3.5 models to be registered"
    assert all(
        m.quant_type in {QuantType.NONE, QuantType.GGUF} for m in qwen3_5_models
    )
    assert all(m.is_multimodal is False for m in qwen3_5_models)
    assert not any("bnb-4bit" in m.model_path for m in qwen3_5_models)


def test_qwen3_5_loader_forwards_load_in_4bit_flag(monkeypatch):
    captured = {}

    class _DummyConfig:
        def __init__(self):
            self.rope_scaling = None
            self.architectures = ["Qwen3_5ForConditionalGeneration"]
            self.auto_map = {}

    class _DummyHfFileSystem:
        def __init__(self, *args, **kwargs):
            pass

        def glob(self, *args, **kwargs):
            return []

    def _raise_peft(*args, **kwargs):
        raise RuntimeError("not a peft model")

    def _fake_fastmodel_from_pretrained(**kwargs):
        captured.update(kwargs)
        return object(), object()

    monkeypatch.setattr(loader_module, "hf_login", lambda token: token)
    monkeypatch.setattr(loader_module.AutoConfig, "from_pretrained", lambda *a, **k: _DummyConfig())
    monkeypatch.setattr(loader_module.PeftConfig, "from_pretrained", _raise_peft)
    monkeypatch.setattr(
        loader_module, "get_transformers_model_type", lambda *a, **k: ["qwen3_5"]
    )
    monkeypatch.setattr(loader_module, "HfFileSystem", _DummyHfFileSystem)
    monkeypatch.setattr(
        loader_module.FastModel,
        "from_pretrained",
        staticmethod(_fake_fastmodel_from_pretrained),
    )

    loader_module.FastLanguageModel.from_pretrained(
        model_name = "Qwen/Qwen3.5-4B",
        load_in_4bit = True,
        use_exact_model_name = True,
    )

    assert captured["model_name"] == "Qwen/Qwen3.5-4B"
    assert captured["load_in_4bit"] is True


def test_qwen3_5_qat_requires_full_finetuning(monkeypatch):
    monkeypatch.setattr(loader_module, "hf_login", lambda token: token)
    monkeypatch.setattr(loader_module, "patch_compiled_autograd", lambda: None)
    monkeypatch.setattr(loader_module, "patch_compiling_bitsandbytes", lambda: None)

    with pytest.raises(ValueError, match = "full_finetuning=True"):
        loader_module.FastModel.from_pretrained(
            model_name = "unsloth/Qwen3.5-4B",
            full_finetuning = False,
            qat_scheme = "phone-deployment",
            use_exact_model_name = True,
            load_in_4bit = False,
        )


def test_qwen3_5_phone_deployment_remaps_to_int8_int4(monkeypatch):
    captured_qat_scheme = {"value": None}

    class _DummyConfig:
        def __init__(self):
            self.rope_scaling = None
            self.architectures = ["Qwen3_5ForConditionalGeneration"]
            self.auto_map = {}

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()

    class _DummyHfFileSystem:
        def __init__(self, *args, **kwargs):
            pass

        def glob(self, *args, **kwargs):
            return []

    def _raise_peft(*args, **kwargs):
        raise RuntimeError("not a peft model")

    def _fake_prepare_for_qat(model, qat_scheme):
        captured_qat_scheme["value"] = qat_scheme
        return model

    monkeypatch.setattr(loader_module, "hf_login", lambda token: token)
    monkeypatch.setattr(loader_module, "patch_compiled_autograd", lambda: None)
    monkeypatch.setattr(loader_module, "patch_compiling_bitsandbytes", lambda: None)
    monkeypatch.setattr(loader_module, "patch_loss_functions", lambda *a, **k: None)
    monkeypatch.setattr(
        loader_module,
        "apply_unsloth_gradient_checkpointing",
        lambda *a, **k: a[0],
    )
    monkeypatch.setattr(
        loader_module,
        "unsloth_compile_transformers",
        lambda *a, **k: (["qwen3_5"], True),
    )
    monkeypatch.setattr(loader_module.AutoConfig, "from_pretrained", lambda *a, **k: _DummyConfig())
    monkeypatch.setattr(loader_module.PeftConfig, "from_pretrained", _raise_peft)
    monkeypatch.setattr(
        loader_module, "get_transformers_model_type", lambda *a, **k: ["qwen3_5"]
    )
    monkeypatch.setattr(loader_module, "HfFileSystem", _DummyHfFileSystem)
    monkeypatch.setattr(
        loader_module.FastBaseModel,
        "from_pretrained",
        staticmethod(lambda **kwargs: (_DummyModel(), object())),
    )
    monkeypatch.setattr(
        loader_module.FastModel,
        "_prepare_for_qat",
        staticmethod(_fake_prepare_for_qat),
    )

    loader_module.FastModel.from_pretrained(
        model_name = "unsloth/Qwen3.5-4B",
        full_finetuning = True,
        qat_scheme = "phone-deployment",
        use_exact_model_name = True,
        load_in_4bit = False,
    )

    assert captured_qat_scheme["value"] == "int8-int4"
