from codenames_solvers.models import DefaultFormatAdapter  # noqa: CPY001, D100


def test_adapter_uses_init_cache():  # noqa: ANN201, D103
    board_to_model = {"foo": "bar"}
    adapter = DefaultFormatAdapter(board_to_model=board_to_model)
    assert adapter.to_board_format("bar") == "foo"  # noqa: S101
    assert adapter.to_model_format("foo") == "bar"  # noqa: S101


def test_adapter_finds_variation():  # noqa: ANN201, D103
    model_words = {"black_hole", "bigbang"}

    def checker(word: str) -> bool:
        return word in model_words

    adapter = DefaultFormatAdapter(existence_checker=checker)

    assert adapter.to_model_format("black hole") == "black_hole"  # noqa: S101
    assert adapter.to_model_format("big bang") == "bigbang"  # noqa: S101
    assert adapter.to_board_format("black_hole") == "black hole"  # noqa: S101
    assert adapter.to_board_format("bigbang") == "big bang"  # noqa: S101
