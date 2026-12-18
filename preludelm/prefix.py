"""Prepare immutable Qwen4 chat prefixes without sampling or padding."""

import base64
from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image

from .qwen4 import visual_tokens


class InvalidInput(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise InvalidInput(message)


def decode(data):
    require(
        isinstance(data, str) and 0 < len(data) <= 16 * 1024**2,
        "Invalid or oversized base64 payload",
    )
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:
        raise InvalidInput("Invalid base64") from None


async def normalize(messages, transcribe=None):
    """Discard media bytes after processing. Keep placeholders for prefix checks."""
    result, images = [], []
    require(isinstance(messages, list), "Expected messages")
    for message in messages:
        require(
            isinstance(message, dict) and set(message) == {"role", "content"},
            "Expected role and content",
        )
        role = message["role"]
        require(role in ("system", "user", "assistant"), "Unsupported role")
        content = message["content"]
        if not isinstance(content, str):
            require(
                role == "user" and isinstance(content, list) and content,
                "Invalid content",
            )
            parts = []
            for part in content:
                require(isinstance(part, dict), "Invalid content part")
                kind = part.get("type")
                if kind == "text":
                    require(isinstance(part.get("text"), str), "Expected text")
                    parts.append({"type": "text", "text": part["text"]})
                elif kind == "image_url":
                    uri = part.get("image_url")
                    require(isinstance(uri, dict), "Expected image_url.url")
                    url = uri.get("url")
                    marker = "data:image/jpeg;base64,"
                    require(
                        isinstance(url, str) and url.startswith(marker),
                        "Use an inline JPEG data URL",
                    )
                    data = url[len(marker) :]
                    try:
                        with Image.open(BytesIO(decode(data))) as img:
                            require(
                                img.format == "JPEG"
                                and img.width * img.height <= 16777216,
                                "Expected JPEG up to 16 MP",
                            )
                            img.verify()
                    except (OSError, Image.DecompressionBombError):
                        raise InvalidInput("Invalid JPEG") from None
                    images.append(data)
                    parts.append({"type": "image"})
                elif kind == "input_audio":
                    require(
                        transcribe is not None,
                        "Configure local ASR or send finalized transcript text",
                    )
                    audio = part.get("input_audio")
                    require(
                        isinstance(audio, dict)
                        and audio.get("format") in ("wav", "mp3"),
                        "Expected wav or mp3",
                    )
                    raw = decode(audio.get("data"))
                    parts.append(
                        {"type": "text", "text": await transcribe(raw, audio["format"])}
                    )
                else:
                    raise InvalidInput("Unsupported content part")
            content = parts
        result.append({"role": role, "content": content})
    return result, images


@dataclass
class Prefix:
    sid: str
    messages: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    committed: int = 0
    expires: float = 0

    def build(self, tokenizer, messages, images, *, final):
        history = self.messages + messages
        require(history, "Empty conversation")

        def render(turns, generate):
            return tokenizer.apply_chat_template(
                turns,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=generate,
                enable_thinking=False,
            )

        try:
            ids = render(history, True)
            if not final:
                # Future turns and immediate generation both start with IM_START.
                # Only their longest common prefix may be committed now.
                other = render(history + [{"role": "user", "content": "."}], False)
                common = next(
                    (
                        i
                        for i, (l, r) in enumerate(zip(ids, other, strict=False))
                        if l != r
                    ),
                    min(len(ids) - 1, len(other)),
                )
                ids = ids[:common]
        except (KeyError, TypeError, ValueError):
            raise InvalidInput("Qwen4 could not render these messages") from None
        require(
            ids[: len(self.ids)] == self.ids, "Template changed the committed prefix"
        )
        tail = ids[len(self.ids) :]
        extra = sum(visual_tokens(img) - 1 for img in images)
        if not final:
            trim = (len(tail) + extra) % 4
            if trim:
                tail = tail[:-trim]
        require(tail, "Not enough new tokens to commit")
        if images:
            require(
                tail.count(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
                == len(images),
                "Image boundary is unaligned. Append a text part after the image.",
            )
        return tail, len(tail) + extra
