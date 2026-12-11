from utils import configure_logging  # noqa: CPY001, D104

configure_logging(formatter="print", level="INFO", mute_solvers=True, mute_online=False)
