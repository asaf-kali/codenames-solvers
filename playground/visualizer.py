import webbrowser  # noqa: CPY001, D100
from typing import List, Tuple  # noqa: UP035

import networkx as nx
from pyvis.network import Network

RENDERED_FILE_NAME = "nx.html"
ORIGINAL_SCRIPT_NAME = "https://cdnjs.cloudflare.com/ajax/libs/vis/4.16.1/vis-network.min.js"
LOCAL_SCRIPT_NAME = "visualizer/vis-network.min.js"


def render(nx_graph: nx.Graph):  # noqa: ANN201, D103
    nt = Network("900px", "900px")
    nt.from_nx(nx_graph)
    nt.show_buttons(filter_="physics")
    nt.show(RENDERED_FILE_NAME)
    with open(RENDERED_FILE_NAME) as file:  # noqa: PTH123
        content = file.read()
    content = content.replace(ORIGINAL_SCRIPT_NAME, LOCAL_SCRIPT_NAME)
    with open(RENDERED_FILE_NAME, "w") as file:  # noqa: PTH123
        file.write(content)
    webbrowser.open(RENDERED_FILE_NAME)


def pretty_print_similarities(results: List[Tuple[str, float]]):  # noqa: ANN201, D103, UP006
    for result in results:
        word, grade = result
        print(f"{grade:.3f}: {word}")  # noqa: T201
