import logging  # noqa: CPY001, D100

import matplotlib.pyplot as plt
import numpy as np
from codenames.generic.board import Board
from codenames.generic.move import Guess
from codenames.generic.state import OperativeState
from codenames.generic.team import Team
from gensim.models import KeyedVectors

from codenames_solvers.cli import CLIOperative
from codenames_solvers.models import (
    DEFAULT_MODEL_ADAPTER,
    ModelFormatAdapter,
    load_language,
)

log = logging.getLogger(__name__)


class ModelAwareCliOperative(CLIOperative):  # noqa: D101
    def __init__(  # noqa: ANN204, D107
        self,
        name: str,
        team: Team,
        model: KeyedVectors = None,  # ty: ignore[invalid-parameter-default]
        model_adapter: ModelFormatAdapter = DEFAULT_MODEL_ADAPTER,
    ):
        super().__init__(name=name, team=team)
        self.model: KeyedVectors = model
        self.model_adapter = model_adapter

    def on_game_start(self, board: Board):  # noqa: ANN201, D102
        self.model = load_language(language=board.language)

    def guess(self, game_state: OperativeState) -> Guess:  # noqa: D102
        self.show_sims(game_state)
        return super().guess(game_state)

    def show_sims(self, game_state: OperativeState):  # noqa: ANN201, D102
        current_clue_word = game_state.current_clue.formatted_word
        model_formatted_clue = self.model_format(current_clue_word)
        sims = []
        annotations = []
        for card in game_state.board.cards:
            word = str(card)
            if card.revealed:
                sim = np.nan
                annotation = f"{word[::-1]}:-"
            else:
                sim = self.model.similarity(model_formatted_clue, word)
                annotation = f"{word[::-1]}:{sim:.2f}"
            sims.append(sim)
            annotations.append(annotation)
        # plot
        fig, ax = plt.subplots()  # pylint disable=invalid-name
        sims_to_show = np.zeros((5, 5))
        # Loop over data dimensions and create text annotations.
        for i, (ann, sim) in enumerate(zip(annotations, sims, strict=True)):  # type: ignore  # noqa: PGH003
            row = i // 5
            col = i % 5
            sims_to_show[row, col] = sim
            _ = ax.text(col, row, ann, ha="center", va="center", color="w")
        ax.imshow(sims_to_show)
        title = f"{model_formatted_clue[::-1]}:{game_state.current_clue.card_amount}"
        ax.set_title(title)
        plt.grid(False)  # noqa: FBT003
        fig.set_size_inches(10, 10)
        plt.show(block=True)

    def model_format(self, word: str) -> str:  # noqa: D102
        return self.model_adapter.to_model_format(word)

    def board_format(self, word: str) -> str:  # noqa: D102
        return self.model_adapter.to_board_format(word)
