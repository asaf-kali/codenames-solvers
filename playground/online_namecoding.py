import logging  # noqa: CPY001, D100
import os

from codenames.game.exceptions import QuitGame  # ty: ignore[import-not-found]
from codenames.online.namecoding.adapter import NamecodingLanguage  # ty: ignore[import-not-found]
from codenames.online.namecoding.game_runner import NamecodingGameRunner  # ty: ignore[import-not-found]

from codenames_solvers.models import (
    DEFAULT_MODEL_ADAPTER,
    HEBREW_SUFFIX_ADAPTER,
    IS_STEMMED_ENV_KEY,
    MODEL_NAME_ENV_KEY,
    ModelIdentifier,
    load_language_async,
)
from codenames_solvers.naive import NaiveOperative, NaiveSpymaster  # ty: ignore[missing-module-member]
from playground.printer import print_results
from utils import configure_logging

configure_logging(level="INFO", mute_solvers=False, mute_online=False)
log = logging.getLogger(__name__)

model_id = ModelIdentifier(language="english", model_name="wiki-50", is_stemmed=False)
# model_id = ModelIdentifier("english", "google-300", False)
# model_id = ModelIdentifier("hebrew", "twitter", False)
# model_id = ModelIdentifier(language="hebrew", model_name="ft-200", is_stemmed=False)
# model_id = ModelIdentifier("hebrew", "skv-ft-150", True)
# model_id = ModelIdentifier("hebrew", "skv-cbow-150", True)

os.environ[MODEL_NAME_ENV_KEY] = model_id.model_name
os.environ[IS_STEMMED_ENV_KEY] = "1" if model_id.is_stemmed else ""

load_language_async(language=model_id.language)  # type: ignore  # noqa: PGH003
namecoding_language = NamecodingLanguage.HEBREW if model_id.language == "hebrew" else NamecodingLanguage.ENGLISH
adapter = HEBREW_SUFFIX_ADAPTER if model_id.language == "hebrew" and model_id.is_stemmed else DEFAULT_MODEL_ADAPTER


def run_online():  # noqa: ANN201, D103
    log.info("Running online game...")
    online_manager = None
    try:
        # blue_spymaster = GPTSpymaster(name="Einstein", api_key=GPT_API_KEY)
        blue_spymaster = NaiveSpymaster("Einstein", model_identifier=model_id, model_adapter=adapter)  # noqa: PGH004
        red_spymaster = NaiveSpymaster(name="Yoda", model_identifier=model_id, model_adapter=adapter)  # noqa: PGH004
        blue_operative = NaiveOperative(name="Newton", model_identifier=model_id, model_adapter=adapter)  # noqa: PGH004
        # red_operative = GPTOperative(name="Anakin", api_key=GPT_API_KEY)
        red_operative = NaiveOperative(name="Anakin", model_identifier=model_id, model_adapter=adapter)  # noqa: PGH004
        online_manager = NamecodingGameRunner(
            blue_spymaster, red_spymaster, blue_operative, red_operative, show_host=True
        )
        # online_manager = NamecodingGameRunner(blue_spymaster, red_spymaster, blue_operative, red_operative, show_host=False)  # noqa: E501
        online_manager.auto_start(language=namecoding_language, clock=False)
    except QuitGame:
        log.info("Game quit")
    except:  # noqa: E722, PGH004
        log.exception("Error occurred")
    finally:
        print_results(online_manager.game_runner)  # ty: ignore[missing-union-attribute]
        online_manager.close()  # ty: ignore[missing-union-attribute]


if __name__ == "__main__":
    run_online()
