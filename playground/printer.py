import logging  # noqa: CPY001, D100
from typing import Optional

from codenames.generic.move import ClueMove, GuessMove, Move, PassMove  # ty: ignore[missing-module-member]
from codenames.generic.player import Player, PlayerRole
from codenames.generic.runner import GameRunner  # ty: ignore[missing-module-member]
from codenames.generic.state import GameState  # ty: ignore[missing-module-member]

log = logging.getLogger(__name__)


def print_results(game_runner: Optional[GameRunner]):  # noqa: ANN201, D103, UP045
    if game_runner is None or game_runner.state is None:
        return
    state = game_runner.state
    _print_board(state)
    _print_moves(game_runner)
    _print_result(state)


def _print_board(state: GameState):  # noqa: ANN202
    log.info("")
    log.info(f"\n{state.board}")  # noqa: G004


def _print_moves(game_runner: GameRunner):  # noqa: ANN202
    log.info("")
    log.info("Game moves:")
    hint_count = 0
    state = game_runner.state
    for move in state.moves:
        player = _get_player(game_runner, move)
        if isinstance(move, ClueMove):
            hint = state.raw_hints[hint_count]
            hint_count += 1
            log.info(f"{player} said '{hint.word}' for words: {hint.for_words}")  # noqa: G004
        elif isinstance(move, GuessMove):
            given_guess = move.given_guess
            log.info(f"   {player} said: {given_guess}")  # noqa: G004
        elif isinstance(move, PassMove):
            log.info(f"   {player} passed the turn.")  # noqa: G004


def _get_player(game_runner: GameRunner, move: Move) -> Player:
    role = PlayerRole.HINTER if isinstance(move, ClueMove) else PlayerRole.GUESSER  # ty: ignore[missing-attribute]
    return game_runner.players.get_player(team=move.team, role=role)


def _print_result(state: GameState):  # noqa: ANN202
    red_score = len([card for card in state.board.red_cards if card.revealed])
    blue_score = len([card for card in state.board.blue_cards if card.revealed])
    log.info("")
    log.info(f"Score: 🟦 {blue_score} - {red_score} 🟥")  # noqa: G004
    log.info(f"Winner: {state.winner}")  # noqa: G004
