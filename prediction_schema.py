"""Validated input contract for the historical Titanic demo."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PassengerInput(BaseModel):
    Name: str = Field(default="", max_length=300)
    Sex: Literal["male", "female"]
    Pclass: Literal[1, 2, 3] = 3
    Embarked: Literal["S", "C", "Q"] = "S"
    Age: float | None = Field(default=None, ge=0, le=100)
    Fare: float | None = Field(default=14.45, ge=0, le=600)
    SibSp: int = Field(default=0, ge=0, le=50)
    Parch: int = Field(default=0, ge=0, le=50)
    Cabin: str | None = Field(default=None, max_length=100)

    @field_validator("Sex", mode="before")
    @classmethod
    def normalize_sex(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("Cabin", mode="before")
    @classmethod
    def normalize_cabin(cls, value):
        return None if isinstance(value, str) and not value.strip() else value
