from logging.config import dictConfig  # noqa: CPY001, D100
from typing import Optional

from the_spymaster_util.logger import get_dict_config


def configure_logging(  # noqa: ANN201, D103
    formatter: Optional[str] = None,  # noqa: UP045
    level: Optional[str] = None,  # noqa: UP045
    mute_solvers: bool = False,  # noqa: ARG001, FBT001, FBT002
    mute_online: bool = True,  # noqa: ARG001, FBT001, FBT002, UP045
):
    # handlers = {
    #     "file": {
    #         "class": "logging.FileHandler",
    #         "filename": "run.log",
    #         "formatter": "debug",
    #     },
    # }
    loggers = {
        "selenium": {"level": "INFO"},
        "urllib3": {"level": "INFO"},
        "matplotlib.font_manager": {"propagate": False},
        "the_spymaster_util.async_task_manager": {"level": "INFO"},
        "openai": {"level": "INFO"},
    }
    dict_config = get_dict_config(
        std_formatter=formatter,  # ty: ignore[invalid-argument-type]
        root_log_level=level,  # ty: ignore[invalid-argument-type]
        # extra_handlers=handlers,
        extra_loggers=loggers,
    )
    # dict_config["root"]["handlers"].append("file")

    # if mute_solvers:
    # dict_config["loggers"]["solvers"] = {"handlers": ["file"], "propagate": False}  # type: ignore  # noqa: PGH003
    # if mute_online:
    # dict_config["loggers"]["codenames.online"] = {"handlers": ["file"], "propagate": False}  # type: ignore  # noqa: PGH003
    dictConfig(dict_config)
    print("Logging configured.")  # noqa: T201
