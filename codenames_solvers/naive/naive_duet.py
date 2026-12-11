from codenames.duet.player import DuetPlayer  # noqa: CPY001, D100
from codenames.duet.state import DuetOperativeState, DuetSpymasterState
from codenames.duet.team import DuetTeam
from codenames.generic.board import Board
from codenames.generic.move import Clue, GivenClue, GivenGuess, Guess
from codenames.generic.player import Operative, Spymaster


class UnifiedDuetPlayer(DuetPlayer):  # noqa: D101
    def __init__(self, name: str, spymaster: Spymaster, operative: Operative):  # noqa: ANN204, D107
        super().__init__(name, team=DuetTeam.MAIN)
        self.spymaster = spymaster
        self.operative = operative

    def give_clue(self, game_state: DuetSpymasterState) -> Clue:  # noqa: D102
        return self.spymaster.give_clue(game_state)

    def guess(self, game_state: DuetOperativeState) -> Guess:  # noqa: D102
        return self.operative.guess(game_state)

    def on_game_start(self, board: Board):  # noqa: ANN201, D102
        self.spymaster.on_game_start(board)
        self.operative.on_game_start(board)

    def on_clue_given(self, given_clue: GivenClue):  # noqa: ANN201, D102
        self.spymaster.on_clue_given(given_clue)
        self.operative.on_clue_given(given_clue)

    def on_guess_given(self, given_guess: GivenGuess):  # noqa: ANN201, D102
        self.spymaster.on_guess_given(given_guess)
        self.operative.on_guess_given(given_guess)
