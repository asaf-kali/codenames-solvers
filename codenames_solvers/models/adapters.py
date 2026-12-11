import logging  # noqa: CPY001, D100
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Set  # noqa: UP035

log = logging.getLogger(__name__)
ExistenceChecker = Callable[[str], bool]
FormatMapping = Dict[str, str]  # noqa: UP006

SUFFIX_LETTER_TO_NON_SUFFIX_LETTER = {
    "ך": "כ",
    "ם": "מ",
    "ן": "נ",  # noqa: RUF001
    "ף": "פ",
    "ץ": "צ",
}
NON_SUFFIX_LETTER_TO_SUFFIX_LETTER = {v: k for k, v in SUFFIX_LETTER_TO_NON_SUFFIX_LETTER.items()}
HEBREW_SUFFIX_LETTERS = tuple(SUFFIX_LETTER_TO_NON_SUFFIX_LETTER.keys())
HEBREW_NON_SUFFIX_LETTERS = tuple(SUFFIX_LETTER_TO_NON_SUFFIX_LETTER.values())
COMMON_SPLITTERS = {" ", "-", ".", "_"}


class ModelFormatAdapter(ABC):  # noqa: D101
    def __init__(  # noqa: ANN204, D107
        self,
        existence_checker: Optional[ExistenceChecker] = None,  # noqa: UP045
        board_to_model: Optional[FormatMapping] = None,  # noqa: UP045
        splitters: Optional[Set[str]] = None,  # noqa: UP006, UP045
    ):
        self.checker = existence_checker
        self._board_to_model: FormatMapping = {}
        self._model_to_board: FormatMapping = {}
        self._splitters = splitters or COMMON_SPLITTERS
        if board_to_model:
            for board, model in board_to_model.items():
                self.cache_match(board=board, model=model)

    def cache_match(self, board: str, model: str):  # noqa: ANN201, D102
        self._board_to_model[board] = model
        self._model_to_board[model] = board

    def clear_cache(self):  # noqa: ANN201, D102
        self._board_to_model = {}
        self._model_to_board = {}

    def to_model_format(self, word: str) -> str:  # noqa: D102
        if word in self._board_to_model:
            return self._board_to_model[word]
        model_format = self._to_model_format(word)
        if not self.checker or self.checker(model_format):
            self.cache_match(board=word, model=model_format)
            return model_format
        variation = self.find_existing_variation(expression=model_format)
        self.cache_match(board=word, model=variation)
        return variation

    def to_board_format(self, word: str) -> str:  # noqa: D102
        if word in self._model_to_board:
            return self._model_to_board[word]
        board_format = self._to_board_format(word)
        self.cache_match(board=board_format, model=word)
        return board_format

    def find_existing_variation(self, expression: str) -> str:
        """
        Given a string expression that does not exist in the model, tries to find a variation of the expression that
        exists in the model. If no variation is found, returns the original expression.
        """  # noqa: D205
        if not self.checker:
            return expression
        for splitter in self._splitters:
            if splitter not in expression:
                continue
            tokens = expression.split(splitter)
            other_splitters = {""} | self._splitters - {splitter}
            for other_splitter in other_splitters:
                joined = other_splitter.join(tokens)
                if self.checker(joined):
                    log.info(f"Found existing variation for [{expression}]: [{joined}]")  # noqa: G004
                    return joined
        log.warning(f"Could not find existing variation for [{expression}]")  # noqa: G004
        return expression

    @abstractmethod
    def _to_model_format(self, word: str) -> str: ...

    @abstractmethod
    def _to_board_format(self, word: str) -> str: ...

    def to_model_formats(self, word: str) -> List[str]:  # noqa: D102, UP006
        return [self.to_model_format(word)]

    def to_board_formats(self, word: str) -> List[str]:  # noqa: D102, UP006
        return [self.to_board_format(word)]


class DefaultFormatAdapter(ModelFormatAdapter):  # noqa: D101
    def _to_model_format(self, word: str) -> str:
        return word.replace(". ", ".").lower()

    def _to_board_format(self, word: str) -> str:
        return word


def replace_to_non_suffix_letter(word: str) -> str:  # noqa: D103
    if not word.endswith(HEBREW_SUFFIX_LETTERS):
        return word
    suffix_letter = word[-1]
    return word[:-1] + SUFFIX_LETTER_TO_NON_SUFFIX_LETTER[suffix_letter]


def replace_to_suffix_letter(word: str) -> str:  # noqa: D103
    if not word.endswith(HEBREW_NON_SUFFIX_LETTERS):
        return word
    non_suffix_letter = word[-1]
    return word[:-1] + NON_SUFFIX_LETTER_TO_SUFFIX_LETTER[non_suffix_letter]


class HebrewSuffixAdapter(ModelFormatAdapter):  # noqa: D101
    def _to_model_format(self, word: str) -> str:
        return replace_to_non_suffix_letter(word)

    def _to_board_format(self, word: str) -> str:
        if word.endswith("סקופ"):
            return word
        return replace_to_suffix_letter(word)


DEFAULT_MODEL_ADAPTER = DefaultFormatAdapter()
HEBREW_SUFFIX_ADAPTER = HebrewSuffixAdapter()
