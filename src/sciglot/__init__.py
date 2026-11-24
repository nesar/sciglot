"""sciglot: schema-driven multimodal scientific foundation models and science-language models.

    schema (YAML)  ->  ArrayStore  ->  FoundationModel (masked multimodal pre-training)
                                   ->  TaskSet (YAML Q/A templates, parsers, metrics, rewards)
                                   ->  VLM (encoder lanes -> projectors -> any HF causal LM): align, SFT, GRPO
"""

from .data.store import ArrayStore, StoreWriter
from .model.fm import FMConfig, FoundationModel, MaskingConfig
from .registry import ADAPTERS, FACT_HOOKS, IMAGE_TRANSFORMS, METRICS, MODALITY_TYPES, REWARDS
from .schema import ModalitySpec, Schema
from .text.tasks import TaskSet

from . import data as _data  # noqa: F401  (registers adapters)
from .data import adapters as _adapters  # noqa: F401
from .train import metrics as _metrics  # noqa: F401  (registers metrics)
from .text import scoring as _scoring  # noqa: F401  (registers rewards)

__version__ = "0.1.0"
__all__ = ["ArrayStore", "StoreWriter", "Schema", "ModalitySpec", "FoundationModel", "FMConfig", "MaskingConfig",
           "TaskSet", "ADAPTERS", "FACT_HOOKS", "IMAGE_TRANSFORMS", "METRICS", "MODALITY_TYPES", "REWARDS"]
