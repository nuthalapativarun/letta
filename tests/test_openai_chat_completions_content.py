"""Unit tests for OpenAI image_url content translation (issue #3346)."""

from letta.schemas.letta_message_content import Base64Image, ImageContent, TextContent, UrlImage
from letta.server.rest_api.routers.v1.chat_completions import _translate_openai_content


def test_string_content_passthrough():
    assert _translate_openai_content("hello") == "hello"


def test_text_block_translated():
    result = _translate_openai_content([{"type": "text", "text": "hello"}])
    assert len(result) == 1
    assert isinstance(result[0], TextContent)
    assert result[0].text == "hello"


def test_image_url_base64_translated():
    data = "iVBORw0KGgoAAAANSUhEUgAAAAUA"
    url = f"data:image/png;base64,{data}"
    result = _translate_openai_content([{"type": "image_url", "image_url": {"url": url}}])
    assert len(result) == 1
    assert isinstance(result[0], ImageContent)
    assert isinstance(result[0].source, Base64Image)
    assert result[0].source.media_type == "image/png"
    assert result[0].source.data == data


def test_image_url_http_translated():
    url = "https://example.com/image.jpg"
    result = _translate_openai_content([{"type": "image_url", "image_url": {"url": url}}])
    assert len(result) == 1
    assert isinstance(result[0], ImageContent)
    assert isinstance(result[0].source, UrlImage)
    assert result[0].source.url == url


def test_mixed_content_blocks():
    blocks = [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
    ]
    result = _translate_openai_content(blocks)
    assert len(result) == 2
    assert isinstance(result[0], TextContent)
    assert isinstance(result[1], ImageContent)
