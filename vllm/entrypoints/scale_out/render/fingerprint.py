# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute the server's `render_fingerprint` (layout `rf1`) at startup."""

import math
import time
from argparse import Namespace
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Literal

import huggingface_hub
from fastapi import Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge

import vllm.envs as envs
from vllm.config import ModelConfig
from vllm.entrypoints.serve.engine.protocol import ErrorInfo
from vllm.logger import init_logger
from vllm.renderers import BaseRenderer
from vllm.renderers.chat_utils import load_chat_template
from vllm.renderers.fingerprint import (
    MAX_FINGERPRINT_LENGTH,
    build_manifest,
    collect_files,
    fingerprints_match,
    is_well_formed,
    render_fingerprint,
    renderer_tag,
)
from vllm.transformers_utils.chat_templates import (
    get_chat_template_fallback_path,
    get_chat_template_override_path,
)
from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path
from vllm.utils.mistral import is_mistral_tokenizer
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)

Presence = Literal["hub", "local"]

RENDER_FINGERPRINT_HEADER = "X-Render-Fingerprint"


@dataclass(frozen=True)
class RenderFingerprint:
    render_fingerprint: str
    presence: Presence
    manifest: dict[str, Any]


def _resolve_snapshot(
    source: str, revision: str | None, token: bool | str | None
) -> tuple[Path, Presence]:
    """Local directory of a source's non-weight files.

    For a Hub repo this is the snapshot the tokenizer and processor loaders
    use, so it costs no further download.
    """
    if Path(source).exists():
        return Path(source), "local"

    # Returns the repo ID when the files cannot be fetched.
    path = Path(get_non_weight_snapshot_path(source, revision=revision, token=token))
    if not path.is_dir():
        raise OSError(f"no local snapshot of {source}")
    offline = huggingface_hub.constants.HF_HUB_OFFLINE
    return path, "local" if offline else "hub"


def _renderer_name(model_config: ModelConfig, renderer: BaseRenderer) -> str:
    if model_config.hf_config.model_type == "gpt_oss":
        return "harmony"
    renderer_cls = type(renderer)
    if renderer_cls.__name__ == "DeepseekV41Renderer":
        return "deepseek_v41"
    return renderer_cls.__module__.rsplit(".", 1)[-1]


def _tokenizer_library(renderer: BaseRenderer) -> str:
    tokenizer = renderer.get_tokenizer()
    if is_mistral_tokenizer(tokenizer):
        return f"mistral-common/{package_version('mistral_common')}"
    if getattr(tokenizer, "is_fast", False):
        return f"tokenizers/{package_version('tokenizers')}"
    return f"transformers/{package_version('transformers')}"


def _builtin_chat_template(
    model_config: ModelConfig, renderer: BaseRenderer
) -> str | None:
    """Text of the built-in template the HF renderer uses, if it uses one.

    Raises:
        ValueError: If the server has no tokenizer and the model type has a
            fallback template, which applies only when the tokenizer has none.

    """
    from vllm.renderers.hf import HfRenderer, resolve_chat_template

    if not isinstance(renderer, HfRenderer):
        return None

    tokenizer = renderer.tokenizer
    name = model_config.tokenizer if tokenizer is None else tokenizer.name_or_path
    model_type = model_config.hf_config.model_type
    override = get_chat_template_override_path(model_type, name)
    if override is not None:
        return load_chat_template(override)

    fallback = get_chat_template_fallback_path(model_type, name)
    if fallback is None:
        return None
    if tokenizer is None:
        raise ValueError(
            f"model type {model_type!r} has a fallback chat template, and "
            "without a tokenizer the server cannot tell whether it applies"
        )
    text = load_chat_template(fallback)
    resolved = resolve_chat_template(tokenizer, None, None, model_config=model_config)
    return text if resolved == text else None


def _configured_chat_template(args: Namespace, loaded: str | None) -> str | None:
    """Text of `--chat-template` as given, without newline translation."""
    if not args.chat_template:
        return loaded
    try:
        return Path(args.chat_template).read_bytes().decode("utf-8")
    except OSError:
        # An inline template or a built-in template name.
        return loaded


def _configured_reasoning_parser(args: Namespace) -> str | None:
    """The parser set by `--reasoning-parser` or `--structured-outputs-config`.

    `validate_parsed_serve_args` keeps it, because a model's default parser is
    later resolved into `args.structured_outputs_config` and must stay out.
    """
    configured = getattr(args, "_configured_reasoning_parser", args.reasoning_parser)
    return configured or None


def _flags(
    model_config: ModelConfig,
    args: Namespace,
    renderer: BaseRenderer,
    chat_template: str | None,
    default_chat_template_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    mm_config = model_config.multimodal_config
    language_model_only = bool(mm_config and mm_config.language_model_only)
    multimodal_active = mm_config is not None and not language_model_only
    pruning_rate = (mm_config.video_pruning_rate if mm_config else None) or None

    return {
        "tokenizer_mode": args.tokenizer_mode,
        "config_format": args.config_format,
        "trust_remote_code": args.trust_remote_code,
        "chat_template": _configured_chat_template(args, chat_template),
        "chat_template_fallback": (
            _builtin_chat_template(model_config, renderer)
            if chat_template is None
            else None
        ),
        "chat_template_content_format": args.chat_template_content_format,
        "default_chat_template_kwargs": default_chat_template_kwargs or None,
        "reasoning_parser": _configured_reasoning_parser(args),
        "reasoning_effort_map": args.reasoning_effort_map or None,
        "exclude_tools_when_tool_choice_none": args.exclude_tools_when_tool_choice_none,
        "hf_overrides": args.hf_overrides or None,
        "mm_processor_kwargs": args.mm_processor_kwargs or None,
        "media_io_kwargs": args.media_io_kwargs or None,
        "language_model_only": language_model_only,
        "interleave_mm_strings": bool(mm_config and mm_config.interleave_mm_strings),
        "video_pruning_rate": pruning_rate,
        "video_pruning_method": (
            mm_config.video_pruning_method if mm_config and pruning_rate else None
        ),
        "max_model_len": model_config.max_model_len if multimodal_active else None,
        "trust_request_chat_template": args.trust_request_chat_template,
    }


def compute_render_fingerprint(
    model_config: ModelConfig,
    args: Namespace,
    renderer: BaseRenderer,
    *,
    chat_template: str | None,
    default_chat_template_kwargs: dict[str, Any] | None,
) -> RenderFingerprint | None:
    """Build the manifest from the resolved sources and the render flags.

    Args:
        model_config: The server's model config.
        args: Parsed CLI arguments; flags are recorded as configured.
        renderer: The renderer that produces prompts.
        chat_template: Text of `--chat-template`, if given.
        default_chat_template_kwargs: The server's default template kwargs.

    Returns:
        The fingerprint, or None when it cannot be computed: the sources are
        not on the Hugging Face Hub or a local path, a source cannot be
        fetched, or a flag value has no canonical encoding. The server then
        runs without one. A server without a tokenizer renders nothing: its
        digest covers the same files and flags, and its tag is
        `renderer=none;tokenizer=none`.

    """
    if envs.VLLM_USE_MODELSCOPE:
        logger.info("render_fingerprint is not computed with VLLM_USE_MODELSCOPE.")
        return None

    try:
        return _compute(
            model_config,
            args,
            renderer,
            chat_template=chat_template,
            default_chat_template_kwargs=default_chat_template_kwargs,
        )
    except (OSError, ValueError, TypeError) as e:
        logger.warning("render_fingerprint is not available: %s", e)
        return None


def _compute(
    model_config: ModelConfig,
    args: Namespace,
    renderer: BaseRenderer,
    *,
    chat_template: str | None,
    default_chat_template_kwargs: dict[str, Any] | None,
) -> RenderFingerprint:
    token = model_config.hf_token
    tokenizer_dir, tokenizer_presence = _resolve_snapshot(
        model_config.tokenizer, model_config.tokenizer_revision, token
    )
    config_dir, config_presence = _resolve_snapshot(
        model_config.hf_config_path or model_config.model,
        model_config.hf_config_revision,
        token,
    )
    model_dir, model_presence = _resolve_snapshot(
        model_config.model, model_config.revision, token
    )

    manifest = build_manifest(
        collect_files(tokenizer_dir, config_dir, model_dir),
        _flags(
            model_config, args, renderer, chat_template, default_chat_template_kwargs
        ),
    )
    renders = renderer.tokenizer is not None
    tag = renderer_tag(
        version=VLLM_VERSION,
        renderer=_renderer_name(model_config, renderer) if renders else "none",
        tokenizer=_tokenizer_library(renderer) if renders else "none",
    )
    hub = "hub" in (tokenizer_presence, config_presence, model_presence)
    return RenderFingerprint(
        render_fingerprint=render_fingerprint(manifest, tag),
        presence="hub" if hub else "local",
        manifest=manifest,
    )


@lru_cache(maxsize=1)
def _info_gauge() -> Gauge:
    return Gauge(
        name="vllm:render_fingerprint_info",
        documentation=(
            "Render fingerprint of this server, as a label. Routers read it "
            "to send token IDs only to workers that match their renderer."
        ),
        labelnames=["render_fingerprint"],
        multiprocess_mode="mostrecent",
    )


def export_render_fingerprint_info(fingerprint: RenderFingerprint | None) -> None:
    if fingerprint is not None:
        _info_gauge().labels(fingerprint.render_fingerprint).set(1)


@lru_cache(maxsize=1)
def _checks_counter() -> Counter:
    return Counter(
        name="vllm:render_fingerprint_checks",
        documentation=(
            "Requests carrying prompt token IDs, by the outcome of the "
            "render fingerprint check."
        ),
        labelnames=["result"],
    )


def _error(status: HTTPStatus, err_type: str, message: str, **extra: str):
    error = ErrorInfo(message=message, type=err_type, code=status.value)
    content = {"error": {**error.model_dump(), **extra}}
    return JSONResponse(content=content, status_code=status.value)


_LOG_INTERVAL_S = 60.0
_last_logged: dict[str, float] = {}


def _log_due(reason: str) -> bool:
    # Each caller can send a different value, so limit by time, not by value.
    now = time.monotonic()
    if now - _last_logged.get(reason, -math.inf) < _LOG_INTERVAL_S:
        return False
    _last_logged[reason] = now
    return True


def _log_accepted(reason: str, received: str, expected: str) -> None:
    if not _log_due(reason):
        return
    logger.warning(
        "Render fingerprint %s accepted: received %s, expected %s. "
        "Not logged again for %d s.",
        reason,
        received,
        expected,
        _LOG_INTERVAL_S,
    )


def ensure_render_fingerprint(
    fingerprint: RenderFingerprint | None, args: Namespace
) -> None:
    """Fail startup when the header is required and there is no value to compare.

    Raises:
        ValueError: If `--require-render-fingerprint` is set and this server
            has no render fingerprint.

    """
    if args.require_render_fingerprint and fingerprint is None:
        raise ValueError(
            "--require-render-fingerprint is set, but this server has no render "
            "fingerprint to compare with; see the warning above, or GET "
            "/inference/v1/render_fingerprint."
        )


def check_render_fingerprint(raw_request: Request) -> JSONResponse | None:
    """Compare the caller's `X-Render-Fingerprint` with this server's.

    Returns:
        An error response when the request must be rejected, else None.

    """
    state = raw_request.app.state
    own: RenderFingerprint | None = getattr(state, "render_fingerprint", None)
    if own is None:
        if RENDER_FINGERPRINT_HEADER in raw_request.headers:
            _checks_counter().labels("unavailable").inc()
            if _log_due("unavailable"):
                logger.warning(
                    "A request carries %s, but this server has no render "
                    "fingerprint to compare it with, so it is not checked. "
                    "Not logged again for %d s.",
                    RENDER_FINGERPRINT_HEADER,
                    _LOG_INTERVAL_S,
                )
        return None

    args = state.args
    expected = own.render_fingerprint
    received = raw_request.headers.get(RENDER_FINGERPRINT_HEADER)
    if received is None:
        _checks_counter().labels("absent").inc()
        if not args.require_render_fingerprint:
            return None
        return _error(
            HTTPStatus.BAD_REQUEST,
            "RenderFingerprintRequired",
            f"This server requires the {RENDER_FINGERPRINT_HEADER} header on "
            "requests that carry prompt token IDs.",
            expected=expected,
        )

    # The value is client input: check it before it is compared, logged or
    # returned.
    if not is_well_formed(received):
        _checks_counter().labels("invalid").inc()
        return _error(
            HTTPStatus.BAD_REQUEST,
            "RenderFingerprintInvalid",
            f"The {RENDER_FINGERPRINT_HEADER} header must be "
            "`rf<n>:<sha256 hex>:<renderer tag>`, at most "
            f"{MAX_FINGERPRINT_LENGTH} characters.",
            expected=expected,
        )

    if fingerprints_match(received, expected, args.render_fingerprint_compare):
        _checks_counter().labels("match").inc()
        if received != expected:
            _log_accepted("of another build", received, expected)
        return None

    _checks_counter().labels("mismatch").inc()
    if args.on_render_fingerprint_mismatch == "warn":
        _log_accepted("mismatch", received, expected)
        return None
    return _error(
        HTTPStatus.CONFLICT,
        "RenderFingerprintMismatch",
        "The caller's render fingerprint does not match this server's. Compare "
        "GET /inference/v1/render_fingerprint on both sides to see which input "
        "differs.",
        received=received,
        expected=expected,
    )


def render_fingerprint_headers(raw_request: Request) -> dict[str, str]:
    own = getattr(raw_request.app.state, "render_fingerprint", None)
    return {RENDER_FINGERPRINT_HEADER: own.render_fingerprint} if own else {}
