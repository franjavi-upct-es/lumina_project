"""Configuration validation tests."""

import pytest
from pydantic import ValidationError

from backend.config.settings import Settings


@pytest.mark.parametrize("origins", ["*", ["https://app.example", "*"]])
def test_cors_origins_reject_wildcards(origins: str | list[str]) -> None:
    with pytest.raises(ValidationError, match="Wildcard CORS origins"):
        Settings(_env_file=None, CORS_ORIGINS=origins)


def test_cors_origins_are_normalized() -> None:
    settings = Settings(
        _env_file=None,
        CORS_ORIGINS=" https://app.example, http://localhost:5173 ",
    )

    assert settings.CORS_ORIGINS == [
        "https://app.example",
        "http://localhost:5173",
    ]
