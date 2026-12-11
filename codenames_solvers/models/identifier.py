from pydantic import BaseModel  # noqa: CPY001, D100


class ModelIdentifier(BaseModel):  # noqa: D101
    language: str
    model_name: str
    is_stemmed: bool = False

    def __hash__(self):  # noqa: ANN204, D105
        return hash(f"{self.language}-{self.model_name}-{self.is_stemmed}")

    def __eq__(self, other: object) -> bool:  # noqa: D105
        if not isinstance(other, ModelIdentifier):
            return False
        return (
            self.language == other.language
            and self.model_name == other.model_name
            and self.is_stemmed == other.is_stemmed
        )

    def __str__(self) -> str:  # noqa: D105
        return f"{self.language}/{self.model_name}"
