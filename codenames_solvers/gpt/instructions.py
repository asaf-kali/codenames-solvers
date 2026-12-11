import json  # noqa: CPY001, D100
import os

CURRENT_DIRECTORY = os.path.dirname(os.path.realpath(__file__))  # noqa: PTH120
PROMPTS_FILE_NAME = "prompts.json"


def load_instructions() -> dict:  # noqa: D103
    file_path = os.path.join(CURRENT_DIRECTORY, PROMPTS_FILE_NAME)  # noqa: PTH118
    with open(file_path, "r") as file:  # pylint disable=unspecified-encoding  # noqa: PTH123, UP015
        data = json.load(file)
    return data  # noqa: RET504
