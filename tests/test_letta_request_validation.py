"""Unit tests for LettaRequest.validate_input_or_messages (issue #3303)."""

import pytest
from pydantic import ValidationError

from letta.schemas.letta_request import LettaRequest
from letta.schemas.message import MessageCreate


def _make_message():
    return MessageCreate(role="user", content="hello")


def test_empty_messages_raises_validation_error():
    with pytest.raises(ValidationError, match="must not be empty"):
        LettaRequest(messages=[])


def test_none_messages_and_none_input_raises():
    with pytest.raises(ValidationError):
        LettaRequest()


def test_valid_messages_accepted():
    req = LettaRequest(messages=[_make_message()])
    assert len(req.messages) == 1


def test_valid_input_accepted():
    req = LettaRequest(input="hello")
    assert req.messages is not None
    assert len(req.messages) == 1
