import json  # noqa: CPY001, D100
import logging
import re
from typing import List, Optional  # noqa: UP035

from codenames.classic.player import ClassicPlayer
from codenames.classic.score import Score
from codenames.classic.state import ClassicPlayerState
from codenames.classic.team import ClassicTeam
from codenames.generic.move import GivenClue, GivenGuess
from codenames.generic.player import Spymaster
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from codenames_solvers.gpt.instructions import load_instructions
from codenames_solvers.gpt.moves import ClueMove, GuessMove, Move, PassMove, get_moves

log = logging.getLogger(__name__)
INSTRUCTIONS = load_instructions()
FULL_INSTRUCTIONS = INSTRUCTIONS["full_instructions"]
SHORT_INSTRUCTIONS = INSTRUCTIONS["short_instructions"]
HINTER_TURN_COMMAND = INSTRUCTIONS["spymaster_turn_command"]
GUESSER_TURN_COMMAND = INSTRUCTIONS["operative_turn_command"]


class GPTPlayer(ClassicPlayer):  # noqa: D101
    def __init__(  # noqa: ANN204, D107
        self,
        name: str,
        api_key: str,
        team: ClassicTeam,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0,
    ):
        super().__init__(name=name, team=team)
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    @property
    def role(self) -> str:  # noqa: D102
        return "spymaster" if isinstance(self, Spymaster) else "operative"

    def build_team_repr(self):  # noqa: ANN201, D102
        return f"You are the {self.team} team {self.role}."

    @classmethod
    def build_score_repr(cls, score: Score) -> str:  # noqa: D102
        return (
            f"The current score is: "
            f"Red: {score.red.revealed}/{score.red.total}, "
            f"Blue: {score.blue.revealed}/{score.blue.total}."
        )

    @classmethod
    def build_moves_repr(cls, state: ClassicPlayerState) -> Optional[str]:  # noqa: D102, UP045
        moves: List[Move] = get_moves(state)  # noqa: UP006
        if not moves:
            return None
        moves_repr = []
        for move in moves:
            if isinstance(move, ClueMove):
                moves_repr.append(clue_repr(clue=move.given_clue))
            elif isinstance(move, GuessMove):
                moves_repr.append(guess_repr(guess=move.given_guess))
            elif isinstance(move, PassMove):
                moves_repr.append(pass_repr(move=move))
        return "\n".join(moves_repr)

    def generate_completion(self, messages: List[ChatCompletionMessageParam]) -> dict:  # noqa: D102, UP006
        log.debug("Sending completion request", extra={"payload_size": len(str(messages)), "messages": messages})
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
        )
        response = completion.model_dump()
        usage = response.get("usage")
        log.debug(f"Got completion response, usage: {usage}", extra={"response": response})  # noqa: G004
        return response


def extract_data_from_response(completion_result: dict) -> dict:  # noqa: D103
    response_content: str = completion_result["choices"][0]["message"]["content"]
    data_raw = find_json_in_string(response_content)
    log.debug(f"Parsing content: {data_raw}")  # noqa: G004
    data = json.loads(data_raw)
    return data  # noqa: RET504


def find_json_in_string(data: str) -> str:  # noqa: D103
    match = re.search(r"\{.*}", data)
    if match:
        return match.group(0)
    raise ValueError("No JSON found in string")  # noqa: EM101, TRY003


def clue_repr(clue: GivenClue) -> str:  # noqa: D103
    return f"{clue.team} spymaster said: '{clue.word}', {clue.card_amount} cards."


def guess_repr(guess: GivenGuess) -> str:  # noqa: D103
    return f"{guess.team} operative said: {guess}."


def pass_repr(move: PassMove) -> str:  # noqa: D103
    return f"{move.team} team operative passed the turn."
