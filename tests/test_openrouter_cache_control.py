"""Unit tests for OpenRouter+Anthropic cache_control injection (issue #3351)."""

from letta.llm_api.openai_client import _inject_anthropic_cache_control


def test_system_message_string_gets_cache_control():
    request_data = {"messages": [{"role": "system", "content": "You are a helpful assistant."}]}
    _inject_anthropic_cache_control(request_data)
    system = request_data["messages"][0]
    assert isinstance(system["content"], list)
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert system["content"][0]["text"] == "You are a helpful assistant."


def test_system_message_list_gets_cache_control_on_last_block():
    request_data = {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "block1"}, {"type": "text", "text": "block2"}]},
        ]
    }
    _inject_anthropic_cache_control(request_data)
    content = request_data["messages"][0]["content"]
    assert "cache_control" not in content[0]
    assert content[1]["cache_control"] == {"type": "ephemeral"}


def test_last_user_message_gets_cache_control():
    request_data = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first user"},
            {"role": "assistant", "content": "first reply"},
            {"role": "user", "content": "second user"},
        ]
    }
    _inject_anthropic_cache_control(request_data)
    last_msg = request_data["messages"][-1]
    assert isinstance(last_msg["content"], list)
    assert last_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    # earlier messages should NOT have cache_control added
    earlier_user = request_data["messages"][1]
    assert isinstance(earlier_user["content"], str)


def test_empty_messages_no_error():
    request_data = {"messages": []}
    _inject_anthropic_cache_control(request_data)
    assert request_data["messages"] == []


def test_no_messages_key_no_error():
    request_data = {}
    _inject_anthropic_cache_control(request_data)
    assert request_data == {}
