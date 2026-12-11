import os

RESOURCE_DIR = os.path.join(os.path.dirname(__file__))  # noqa: PTH118, PTH120


def get_resource_path(resource_name: str) -> str:
    return os.path.join(RESOURCE_DIR, resource_name)  # noqa: PTH118
