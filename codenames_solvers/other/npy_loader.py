import logging  # noqa: CPY001, D100
import os
from typing import List  # noqa: UP035

import numpy as np
from gensim.models import KeyedVectors

log = logging.getLogger(__name__)

VECTOR_LENGTH = 100


def load_npy_model(language_base_folder: str, model_name: str, vector_length: int = VECTOR_LENGTH) -> KeyedVectors:  # noqa: D103
    # Where data structure is a `words.txt` and `vectors.npy`.
    log.debug(f"Loading npy model: {model_name}...")  # noqa: G004
    model = KeyedVectors(vector_size=vector_length)
    log.debug("Loading raw data...")
    vectors = _load_vectors(language_base_folder, model_name)
    words = _load_words(language_base_folder, model_name)
    word_number = len(words)
    vectors = vectors[:-10].reshape(word_number, vector_length)
    log.debug("Normalizing...")
    vectors = vectors / np.linalg.norm(vectors, axis=-1)[:, np.newaxis]
    log.debug("Adding to model...")
    model.add_vectors(keys=words, weights=vectors)
    log.debug("Load model done")
    return model


def _load_words(language_base_folder: str, model_name: str) -> List[str]:  # noqa: UP006
    words_file_name = os.path.join(language_base_folder, model_name, "words.txt")  # noqa: PTH118
    with open(words_file_name, encoding="utf-8") as words_file:  # noqa: PTH123
        words = [word.replace("\n", "") for word in words_file.readlines()]  # noqa: FURB129
    return words  # noqa: RET504


def _load_vectors(language_base_folder: str, model_name: str) -> np.ndarray:
    vectors_file_name = os.path.join(language_base_folder, model_name, "vectors.npy")  # noqa: PTH118
    vectors = np.fromfile(vectors_file_name)
    return vectors  # noqa: RET504
