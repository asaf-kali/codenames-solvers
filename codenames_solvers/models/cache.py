import logging  # noqa: CPY001, D100
import os
from os.path import expanduser
from threading import Lock
from typing import Dict, Set  # noqa: UP035

import gensim.downloader as gensim_api
from generic_iterative_stemmer.models import StemmedKeyedVectors
from gensim.models import KeyedVectors

from codenames_solvers.models.identifier import ModelIdentifier

log = logging.getLogger(__name__)


class ModelLoadError(Exception):  # noqa: D101
    def __init__(self, model_identifier: ModelIdentifier, message: str):  # noqa: ANN204, D107
        self.model_identifier = model_identifier
        super().__init__(f"Failed to load model {model_identifier}: {message}")


class ModelNotFoundError(ModelLoadError):  # noqa: D101
    def __init__(self, model_identifier: ModelIdentifier):  # noqa: ANN204, D107
        super().__init__(model_identifier, "Model not found")


class ModelCache:  # noqa: D101
    def __init__(self, language_data_folder: str = "~/.cache/language_data"):  # noqa: ANN204, D107
        self.language_data_folder = language_data_folder
        self._cache: Dict[ModelIdentifier, KeyedVectors] = {}  # noqa: UP006
        self._main_lock = Lock()
        self._model_locks: Dict[ModelIdentifier, Lock] = {}  # noqa: UP006

    def _get_model_lock(self, model_identifier: ModelIdentifier) -> Lock:
        with self._main_lock:
            model_lock = self._model_locks.setdefault(model_identifier, Lock())
        return model_lock  # noqa: RET504

    def get_loaded_model_ids(self) -> Set[ModelIdentifier]:  # noqa: D102, UP006
        with self._main_lock:
            keys = set(self._cache.keys())
        return keys  # noqa: RET504

    def is_loaded(self, model_identifier: ModelIdentifier) -> bool:  # noqa: D102
        return model_identifier in self._cache

    def load_model(self, model_identifier: ModelIdentifier) -> KeyedVectors:  # noqa: D102
        model_lock = self._get_model_lock(model_identifier)
        with model_lock:
            if not self.is_loaded(model_identifier):
                self._cache[model_identifier] = self._load_model(model_identifier)
            return self._cache[model_identifier]

    def _load_model(self, model_identifier: ModelIdentifier) -> KeyedVectors:
        log.info("Loading model...", extra={"model": model_identifier.model_dump()})
        language_base_folder = expanduser(os.path.join(self.language_data_folder, model_identifier.language))  # noqa: PTH111, PTH118
        try:
            return load_kv_format(
                language_base_folder=language_base_folder,
                model_name=model_identifier.model_name,
                is_stemmed=model_identifier.is_stemmed,
            )
        except Exception as local_load_error:  # noqa: BLE001
            log.warning(f"Failed to load local model: {local_load_error}")  # noqa: G004
            try:
                return load_from_gensim(model_identifier)
            except Exception as gensim_load_error:
                log.warning(f"Failed to load model from gensim: {gensim_load_error}")  # noqa: G004
                if isinstance(local_load_error, FileNotFoundError):
                    raise ModelNotFoundError(model_identifier) from gensim_load_error
                raise ModelLoadError(model_identifier, str(local_load_error)) from gensim_load_error


def load_kv_format(language_base_folder: str, model_name: str, is_stemmed: bool = False) -> KeyedVectors:  # noqa: D103, FBT001, FBT002
    model_folder = os.path.join(language_base_folder, model_name)  # noqa: PTH118
    file_path = os.path.join(model_folder, "model.kv")  # noqa: PTH118
    log.debug(f"Looking for [{model_name}] in {file_path}...")  # noqa: G004
    if is_stemmed:  # noqa: SIM108
        model = StemmedKeyedVectors.load(file_path)
    else:
        model = KeyedVectors.load(file_path)
    log.debug(f"Successfully loaded [{model_name}] from {file_path}")  # noqa: G004
    return model


def load_from_gensim(model_identifier: ModelIdentifier) -> KeyedVectors:  # noqa: D103
    log.debug(f"Looking for [{model_identifier.model_name}] in gensim API...")  # noqa: G004
    model = gensim_api.load(model_identifier.model_name)
    log.debug(f"Successfully loaded [{model_identifier.model_name}] from gensim API")  # noqa: G004
    return model
