from typing import List, NamedTuple  # noqa: CPY001, D100, UP035

import numpy as np
from codenames.generic.card import CardColor
from gensim.models import KeyedVectors
from typing_extensions import TypeAlias  # noqa: UP035

SimilaritiesMatrix: TypeAlias = np.ndarray  # noqa: UP040
HeuristicsTensor: TypeAlias = np.ndarray  # noqa: UP040


def get_card_color_index(card_color: CardColor) -> int:  # noqa: D103
    return {
        CardColor.BLUE: 0,  # ty: ignore[missing-attribute]
        CardColor.RED: 1,  # ty: ignore[missing-attribute]
        CardColor.GRAY: 2,  # ty: ignore[missing-attribute]
        CardColor.BLACK: 3,  # ty: ignore[missing-attribute]
    }[card_color]


def normalize_vectors(u: np.ndarray) -> np.ndarray:  # noqa: D103
    norms = np.linalg.norm(u, axis=1)
    normalized = np.divide(u.T, norms).T
    return normalized  # noqa: RET504


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> SimilaritiesMatrix:
    """
    Compute cosine similarity between two word matrices.
    Each row in u and v is a word vector (the first dimension).
    :return: A cosine_similarities matrix, where cosine_similarities[i, j] = cosine_similarity(u[i], v[j])
    """  # noqa: D205, D400, D415
    u_normalized = normalize_vectors(u)
    v_normalized = normalize_vectors(v)
    return (u_normalized @ v_normalized.T).T


class HeuristicsResult(NamedTuple):  # noqa: D101
    similarities: SimilaritiesMatrix
    heuristics: HeuristicsTensor


class HeuristicsCalculator:  # noqa: D101
    def __init__(  # noqa: ANN204, D107, PLR0913, PLR0917
        self,
        model: KeyedVectors,
        board_words: List[str],  # noqa: UP006
        current_heuristic: HeuristicsTensor,
        team_card_color: CardColor,
        alpha: float,
        delta: float,
    ):
        self.model = model
        self.board_words = board_words
        self.current_heuristic = current_heuristic
        self.team_card_color = team_card_color
        self.alpha = alpha
        self.delta = delta

    def calculate_similarities_to_board(self, vocabulary: List[str]) -> SimilaritiesMatrix:  # noqa: UP006
        """
        Calculate similarities between words in vocabulary and words in the board.
        :return: a Similarities matrix `similarities`, where
        similarities[i, j] = cosine_similarity(vocabulary[i], board[j])
        """  # noqa: D205, D400, D415
        vocabulary_vectors = self.model[vocabulary]
        board_vectors = np.array([self.model[word] for word in self.board_words])
        cosine_similarities = cosine_similarity(board_vectors, vocabulary_vectors)
        return cosine_similarities  # noqa: RET504

    def calculate_heuristics_for_vocabulary(self, vocabulary: List[str]) -> HeuristicsResult:  # noqa: D102, UP006
        similarities = self.calculate_similarities_to_board(vocabulary=vocabulary)
        heuristics = self.calculate_heuristics_for_similarities(similarities=similarities)
        return HeuristicsResult(similarities=similarities, heuristics=heuristics)

    def calculate_heuristics_for_similarities(self, similarities: SimilaritiesMatrix) -> HeuristicsTensor:
        """
        Calculate updated board heuristic for each word in the vocabulary.
        :return: a Probability tensor `heuristics`, where
        heuristics[i, j, k] = P(card[j].color = colors[k] | given_clue = vocabulary[i])
        """  # noqa: D205, D400, D415
        vocabulary_size = similarities.shape[0]
        my_color_index = get_card_color_index(self.team_card_color)
        # Futures shape: (vocabulary_size, 25_board_size, 4_card_colors)
        futures = np.array([self.current_heuristic] * vocabulary_size)

        alpha = np.zeros(shape=futures.shape)
        alpha[:, :, my_color_index] = self.alpha * np.maximum(similarities, 0)
        # TODO: Alpha can be negative, think about how to treat this.  # noqa: FIX002, TD002, TD003

        result = futures + self.delta + alpha
        normalized_result = result / result.sum(axis=2)[:, :, None]
        return normalized_result  # noqa: RET504
