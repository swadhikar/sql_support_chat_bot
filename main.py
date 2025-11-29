from typing import TypedDict, Required


class User(TypedDict, total=False):
    name: Required[str]
    age: float
    email: str


