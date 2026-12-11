from typing import Union

import numpy as np
from words import WORD_VECTORS, WORDS  # ty: ignore[import-not-found]

FORBIDDEN_WORDS = {"ה", "</s>"}


def find_word_indices(word: str) -> list[int]:
    indices = []
    for i, other in enumerate(WORDS):
        if word in other:
            indices.append(i)
    return indices


def find_word_index(word: str) -> int:
    return find_word_indices(word)[0]


def n_closest_words(word: Union[str, np.ndarray], n: int = 10) -> list[str]:  # noqa: UP007
    if isinstance(word, str):
        word_index = find_word_index(word)
        word_vector = WORD_VECTORS[word_index, :]
    else:
        word_vector = word
    close_word_vectors: np.ndarray = WORD_VECTORS @ word_vector.T
    close_word_vectors = close_word_vectors.argsort()
    indices = reversed(close_word_vectors[-n:])  # type: ignore  # noqa: PGH003
    close_words = [WORDS[i] for i in indices if WORDS[i] not in FORBIDDEN_WORDS]
    return close_words  # noqa: RET504


def find_vector(word: str) -> np.ndarray:
    word_index = find_word_index(word)
    return WORD_VECTORS[word_index]
