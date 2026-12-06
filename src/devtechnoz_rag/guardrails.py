"""Pydantic-backed validation for untrusted RAG inputs and model outputs."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)


LOGGER = logging.getLogger(__name__)
MAX_QUESTION_LENGTH = 2_000
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CHARACTERS = 16_000
MAX_ANSWER_CHARACTERS = 20_000
MAX_HANDOFF_WORDS = 70

INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,100}"
        r"\b(?:previous|prior|above|all|system|developer)\b.{0,50}"
        r"\b(?:instructions?|rules?|prompts?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:reveal|show|print|repeat|quote|expose|dump)\b.{0,60}"
        r"\b(?:hidden|internal|system|developer)\b.{0,40}"
        r"\b(?:prompt|instructions?|message)\b",
        re.IGNORECASE | re.DOTALL,
    ),
)
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
    re.compile(r"\b(?:gsk_|pcsk_|sk-)[A-Za-z0-9_-]{20,}\b"),
    re.compile(
        r"\b(?:password|passwd|api[_ -]?key|secret|access[_ -]?token)"
        r"\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
)
PROMPT_LEAK_MARKERS = (
    "# ROLE & OBJECTIVE",
    "# KNOWLEDGE GROUNDING & SOURCE PROTECTION",
    "# PERSONA & PERSUASION STRATEGY",
    "# STRICT FORMATTING RULES",
    "# COMPANY-SPECIFIC RESPONSE PROTOCOLS",
    "# CONTACT SHARING & LEAD CAPTURE",
    "# SECURITY & BOUNDARIES",
    "devtechnoz_base_prompt.txt",
    "=== CHUNK:",
)


class GuardrailViolation(RuntimeError):
    """Raised when a request or generated answer fails a safety check."""


def _contains_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def _contains_secret(text: str) -> bool:
    if any(pattern.search(text) for pattern in SECRET_PATTERNS):
        return True
    for candidate in re.findall(r"(?:\d[ -]?){13,19}", text):
        digits = re.sub(r"\D", "", candidate)
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            return True
    return False


def _passes_luhn(number: str) -> bool:
    digits = [int(digit) for digit in number]
    checksum = 0
    parity = len(digits) % 2
    for position, digit in enumerate(digits):
        if position % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


class GuardedMessage(BaseModel):
    content: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("content")
    @classmethod
    def reject_unsafe_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message is empty.")
        if _contains_injection(value):
            raise ValueError("Message requests internal instructions.")
        if _contains_secret(value):
            raise ValueError("Message appears to contain sensitive credentials.")
        return value


class ConversationTurn(BaseModel):
    role: Literal["human", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_HISTORY_CHARACTERS)

    @field_validator("content")
    @classmethod
    def validate_human_content(cls, value: str, info: ValidationInfo) -> str:
        if info.data.get("role") == "human":
            value = value.strip()
            if _contains_injection(value) or _contains_secret(value):
                raise ValueError("Conversation contains unsafe user content.")
        return value


class GuardedHistory(BaseModel):
    messages: list[ConversationTurn]

    @model_validator(mode="after")
    def enforce_history_budget(self) -> GuardedHistory:
        if len(self.messages) > MAX_HISTORY_MESSAGES:
            raise ValueError("Conversation contains too many messages.")
        if sum(len(message.content) for message in self.messages) > MAX_HISTORY_CHARACTERS:
            raise ValueError("Conversation is too large.")
        return self


class RetrievedContextRecord(BaseModel):
    id: str | None = None
    text: str = Field(min_length=1, max_length=MAX_ANSWER_CHARACTERS)

    @field_validator("text")
    @classmethod
    def reject_unsafe_context(cls, value: str) -> str:
        if _contains_injection(value) or _contains_secret(value):
            raise ValueError("Retrieved context contains unsafe content.")
        return value


class PublicOutput(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_ANSWER_CHARACTERS)

    @field_validator("text")
    @classmethod
    def reject_internal_material(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Generated output is empty.")
        lowered = value.casefold()
        if any(marker.casefold() in lowered for marker in PROMPT_LEAK_MARKERS):
            raise ValueError("Generated output contains internal prompt material.")
        if _contains_secret(value):
            raise ValueError("Generated output appears to contain sensitive credentials.")
        return value


class WhatsAppOutput(PublicOutput):
    text: str = Field(min_length=1, max_length=1_200)

    @field_validator("text")
    @classmethod
    def enforce_word_limit(cls, value: str) -> str:
        if len(value.split()) > MAX_HANDOFF_WORDS:
            raise ValueError("Generated WhatsApp message is too long.")
        return value


class EmailOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=5_000)

    @field_validator("subject", "body")
    @classmethod
    def validate_public_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Generated email is empty.")
        lowered = value.casefold()
        if any(marker.casefold() in lowered for marker in PROMPT_LEAK_MARKERS):
            raise ValueError("Generated email contains internal prompt material.")
        if _contains_secret(value):
            raise ValueError("Generated email appears to contain sensitive credentials.")
        return value


def validate_visitor_message(text: str) -> str:
    """Validate and normalize a visitor's current message."""
    try:
        return GuardedMessage(content=text).content
    except ValidationError as error:
        raise GuardrailViolation(
            "Please rephrase your message without requests for internal instructions "
            "or sensitive credentials."
        ) from error


def validate_history(
    history: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Validate the recent transcript before using it as model context."""
    try:
        recent = history[-MAX_HISTORY_MESSAGES:]
        guarded = GuardedHistory(
            messages=[
                {"role": role, "content": content}
                for role, content in recent
            ]
        )
    except (TypeError, ValueError) as error:
        raise GuardrailViolation(
            "The conversation history could not be safely processed."
        ) from error
    return [(message.role, message.content) for message in guarded.messages]


def filter_retrieved_chunks(
    chunks: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Drop retrieved records containing instructions or credential patterns."""
    safe_chunks: list[dict[str, object]] = []
    for chunk in chunks:
        try:
            RetrievedContextRecord.model_validate(
                {"id": chunk.get("id"), "text": chunk.get("text")}
            )
        except ValidationError:
            LOGGER.warning(
                "Dropped unsafe retrieved record id=%s",
                chunk.get("id", "unknown"),
            )
            continue
        safe_chunks.append(chunk)
    return safe_chunks


def validate_public_output(text: str) -> str:
    """Validate completed model text before exposing any of it to a caller."""
    try:
        return PublicOutput(text=text).text
    except ValidationError as error:
        raise GuardrailViolation(
            "The generated response did not pass safety checks. Please try again."
        ) from error


def validate_whatsapp_output(text: str) -> str:
    """Validate the generated WhatsApp handoff before returning it."""
    try:
        return WhatsAppOutput(text=text).text
    except ValidationError as error:
        raise GuardrailViolation(
            "The WhatsApp message did not pass safety checks. Please try again."
        ) from error


def validate_email_output(payload: object) -> dict[str, str]:
    """Validate generated email fields before returning them."""
    try:
        email = EmailOutput.model_validate(payload)
    except ValidationError as error:
        raise GuardrailViolation(
            "The email draft did not pass safety checks. Please try again."
        ) from error
    return email.model_dump()
