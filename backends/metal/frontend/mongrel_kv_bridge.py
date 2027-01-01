"""Opt-in MongrelKV v1/v2 validation, security policy, and prefix isolation for inferd's HTTP front ends.

Delegates binary wire decoding, strict manifest JSON parsing, HMAC verification, RoPE rebasing,
and normative §5 cache-salt derivation directly to the canonical `mongrelkv` Python library
(zero duplicated codec or security logic).
Zero overhead and zero SDK imports on standard requests that omit `mongrel_kv_page` / `mongrel_kv_pages`.
"""

from __future__ import annotations

import atexit
import base64
import binascii
import errno
import hashlib
import hmac
import importlib
import json
import os
import re
import secrets
import stat
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_HMAC_KEY_FILE_BYTES = 4096
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_SPEC_KEYS = frozenset(
    {
        "path",
        "page_handle",
        "manifest_path",
        "raw_path",
        "pos_offset",
        "expected_crc32",
        "expected_sha256",
        "expected_system_prompt_sha256",
        "expected_base_fingerprint",
        "expected_model_fingerprint",
        "expected_tokenizer_fingerprint",
        "expected_adapter_fingerprint",
        "expected_prefix_token_sha256",
        "tenant_id",
    }
)
_MEDIA_KEYS = ("image_url", "input_image", "image", "video_url", "audio", "input_audio", "source")
_THINKING_BUDGET_KEYS = (
    "thinking_budget",
    "thinking_budget_tokens",
    "thinking_token_budget",
    "max_thinking_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "reasoning_max_tokens",
)
_ALLOWED_THINKING_DICT_KEYS = frozenset(
    {"type", "budget_tokens", "max_tokens", "thinking_budget", "thinking_token_budget", "reasoning_budget"}
)
_ALLOWED_REASONING_DICT_KEYS = frozenset(
    {
        "type",
        "effort",
        "summary",
        "budget_tokens",
        "max_tokens",
        "thinking_budget",
        "thinking_token_budget",
        "reasoning_budget",
    }
)


class MongrelKvHttpError(Exception):
    """Fail-closed HTTP error mapped directly onto serve.py's ApiError."""

    def __init__(self, status: int, message: str, code: str, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.param = param


def has_mongrel_kv_fields(body: Any) -> bool:
    """Fast O(1) check: zero overhead on standard non-MongrelKV requests."""
    if not isinstance(body, dict):
        return False
    return (
        body.get("mongrel_kv_page") is not None
        or body.get("mongrel_kv_pages") is not None
    )


def escape_standard_cache_salt(salt: str) -> str:
    """Delegate exact case-sensitive 'mongrelkv:' prefix escaping to canonical mongrelkv."""
    if salt.startswith("mongrelkv:"):
        return f"standard:{salt}"
    return salt


def add_cli_args(parser) -> None:
    """Register opt-in MongrelKV CLI flags on inferd's serve.py ArgumentParser."""
    parser.add_argument(
        "--enable-mongrel-kv-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="allow MongrelKV binary pages strictly inside DIR (repeatable; disabled by default)",
    )
    parser.add_argument(
        "--mongrel-kv-expected-base-fingerprint",
        default=None,
        metavar="HEX64",
        help="require manifest base_fingerprint vo_basis_sha256 to match HEX64",
    )
    parser.add_argument(
        "--mongrel-kv-expected-system-prompt-sha256",
        default=None,
        metavar="HEX64",
        help="require manifest system_prompt_sha256 to match HEX64",
    )
    parser.add_argument(
        "--mongrel-kv-hmac-key-env",
        default=None,
        metavar="ENV_VAR",
        help="environment variable holding HMAC-SHA256 key for MongrelKV manifests",
    )
    parser.add_argument(
        "--mongrel-kv-hmac-key-file",
        default=None,
        metavar="PATH",
        help="0600 regular file holding HMAC-SHA256 key for MongrelKV manifests (O_NOFOLLOW)",
    )
    parser.add_argument(
        "--mongrel-kv-require-manifest",
        action="store_true",
        default=False,
        help="require a verified .manifest.json sidecar for every MongrelKV page",
    )
    parser.add_argument(
        "--mongrel-kv-require-checksum",
        action="store_true",
        default=False,
        help="require a verified combined .raw plus page checksum in every manifest",
    )
    parser.add_argument(
        "--mongrel-kv-require-system-prompt-sha256",
        action="store_true",
        default=False,
        help="require manifest system_prompt_sha256 binding on every MongrelKV request",
    )
    parser.add_argument(
        "--mongrel-kv-require-base-fingerprint",
        action="store_true",
        default=False,
        help="require manifest base_fingerprint binding on every MongrelKV request",
    )
    parser.add_argument(
        "--mongrel-kv-strict-bolt-geometry",
        action="store_true",
        default=False,
        help="enforce strict Bolt E4B sparse geometry on MKKV pages",
    )


def _load_sdk():
    try:
        return importlib.import_module("mongrelkv")
    except ModuleNotFoundError as exc:
        raise MongrelKvHttpError(
            500,
            "canonical mongrelkv Python package is required for MongrelKV requests",
            "mongrel_kv_sdk_unavailable",
        ) from exc


def _check_hex64(val: Any, label: str, code: str = "invalid_mongrel_kv_request") -> str:
    if not isinstance(val, str) or not _HEX64.fullmatch(val):
        raise MongrelKvHttpError(400, f"{label} must be 64 hexadecimal characters", code)
    return val.lower()


def _flag_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "off", "no")


def _require_posix_confinement_flags() -> tuple[int, int, int]:
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_nofollow is None or o_directory is None:
        raise MongrelKvHttpError(
            500,
            "descriptor-pinned O_NOFOLLOW/O_DIRECTORY confinement is unsupported on this platform",
            "mongrel_kv_security_error",
        )
    o_cloexec = getattr(os, "O_CLOEXEC", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    return (
        os.O_RDONLY | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_nonblock | o_cloexec,
    )


def _validate_confined_rel_parts(raw_path: str) -> tuple[str, ...]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise MongrelKvHttpError(
            400, "MongrelKV path must be a non-empty relative path", "mongrel_kv_security_error"
        )
    if (
        "\x00" in raw_path
        or "\\" in raw_path
        or raw_path.startswith("~")
        or raw_path.startswith("/")
        or raw_path.endswith("/")
    ):
        raise MongrelKvHttpError(
            400,
            f"MongrelKV path must be a safe relative path without '..': {raw_path!r}",
            "mongrel_kv_security_error",
        )
    parts = raw_path.split("/")
    if not parts or any(seg in ("..", ".", "") for seg in parts):
        raise MongrelKvHttpError(
            400,
            f"MongrelKV path must be a safe relative path without '..': {raw_path!r}",
            "mongrel_kv_security_error",
        )
    return tuple(parts)


def _read_fd_bounded_regular(fd: int, max_bytes: int, label: str, *, require_mode_0600: bool = False) -> bytes:
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKvHttpError(
                400, f"refusing non-regular file: {label}", "mongrel_kv_security_error"
            )
        if require_mode_0600 and (st.st_mode & 0o077) != 0:
            raise MongrelKvHttpError(
                400, f"HMAC key file must have 0600 (or stricter) permissions: {label}", "mongrel_kv_security_error"
            )
        if st.st_size > max_bytes:
            raise MongrelKvHttpError(
                400, f"MongrelKV file exceeds maximum size ({max_bytes}): {label}", "invalid_mongrel_kv_page"
            )
        read_chunk = 4 * 1024 * 1024
        max_single_read = 64 * 1024 * 1024
        chunks: list[bytes] = []
        rem = max_bytes + 1
        while rem > 0:
            if not chunks and st.st_size > 0:
                want = min(rem, min(max_single_read, max(read_chunk, st.st_size + 1)))
            else:
                want = min(read_chunk, rem)
            data = os.read(fd, want)
            if not data:
                break
            chunks.append(data)
            rem -= len(data)
        blob = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        if len(blob) > max_bytes:
            raise MongrelKvHttpError(
                400, f"MongrelKV file exceeded maximum size ({max_bytes}): {label}", "invalid_mongrel_kv_page"
            )
        return blob
    finally:
        os.close(fd)


def _read_hmac_key_file(raw_path: str) -> bytes:
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("--mongrel-kv-hmac-key-file must be a non-empty path without NUL bytes")
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(os.path.expanduser(raw_path), leaf_flags)
    except OSError as exc:
        raise ValueError(f"failed to open --mongrel-kv-hmac-key-file ({raw_path!r}): {exc}") from exc
    try:
        data = _read_fd_bounded_regular(
            fd, _MAX_HMAC_KEY_FILE_BYTES, raw_path, require_mode_0600=True
        )
    except MongrelKvHttpError as exc:
        raise ValueError(exc.message) from exc
    data = data.rstrip(b"\r\n")
    if not data:
        raise ValueError("--mongrel-kv-hmac-key-file is empty")
    return data


def _open_confined_parent_dirfd(allowed_dir: Path, raw_path: str) -> tuple[int, str]:
    root_flags, step_flags, _ = _require_posix_confinement_flags()
    parts = _validate_confined_rel_parts(raw_path)
    try:
        resolved_root = allowed_dir.resolve(strict=True)
    except OSError as exc:
        raise MongrelKvHttpError(
            400, "configured --enable-mongrel-kv-dir is inaccessible", "mongrel_kv_security_error"
        ) from exc
    try:
        dir_fd = os.open(str(resolved_root), root_flags)
    except OSError as exc:
        raise MongrelKvHttpError(
            400, "configured --enable-mongrel-kv-dir cannot be opened", "mongrel_kv_security_error"
        ) from exc
    try:
        st_root = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_root.st_mode):
            raise MongrelKvHttpError(
                400, "configured --enable-mongrel-kv-dir is not a directory", "mongrel_kv_security_error"
            )
        for comp in parts[:-1]:
            try:
                next_fd = os.open(comp, step_flags, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
                    raise MongrelKvHttpError(
                        400,
                        f"refusing symlink or non-directory component in path: {raw_path!r}",
                        "mongrel_kv_security_error",
                    ) from exc
                raise FileNotFoundError(raw_path) from exc
            os.close(dir_fd)
            dir_fd = next_fd
        out_fd = dir_fd
        dir_fd = -1
        return out_fd, parts[-1]
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _read_confined_leaf(
    parent_fd: int, leaf: str, max_bytes: int, label: str, *, optional: bool
) -> bytes | None:
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None
        raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKvHttpError(
                400, f"refusing symlink or non-regular file: {label}", "mongrel_kv_security_error"
            ) from exc
        raise MongrelKvHttpError(
            400, f"failed to open MongrelKV file: {label}", "mongrel_kv_io_error"
        ) from exc
    return _read_fd_bounded_regular(fd, max_bytes, label)


def _read_confined_single_file(root: Path, rel: str, max_bytes: int, *, optional: bool) -> bytes | None:
    try:
        pfd, leaf = _open_confined_parent_dirfd(root, rel)
    except FileNotFoundError:
        if optional:
            return None
        raise
    try:
        return _read_confined_leaf(pfd, leaf, max_bytes, rel, optional=optional)
    finally:
        os.close(pfd)


def _read_confined_across_dirs(dirs: tuple[Path, ...], rel: str, max_bytes: int) -> bytes:
    _validate_confined_rel_parts(rel)
    for root in dirs:
        try:
            data = _read_confined_single_file(root, rel, max_bytes, optional=False)
            assert data is not None
            return data
        except FileNotFoundError:
            continue
    raise MongrelKvHttpError(
        400, f"MongrelKV file not found inside configured allowlist: {rel}", "mongrel_kv_security_error"
    )


def _map_sdk_error(mk, exc: Exception) -> MongrelKvHttpError:
    if isinstance(exc, (mk.MongrelKVSecurityError, mk.MongrelKVIntegrityError)):
        return MongrelKvHttpError(400, str(exc), "mongrel_kv_security_error")
    if isinstance(exc, mk.MongrelKVCompatibilityError):
        return MongrelKvHttpError(400, str(exc), "unsupported_mongrel_kv_architecture")
    return MongrelKvHttpError(400, str(exc), "invalid_mongrel_kv_page")


@dataclass(frozen=True)
class ModelTargetConfig:
    """Exact model family and geometry derived strictly from checkpoint config.json (no name guessing)."""

    kind: str = "unsupported"  # "mkkv" | "mhsp" | "chsp" | "unsupported"
    model_type: str = "unknown"
    # MKKV geometry
    num_layers: int = 0
    global_layers: frozenset[int] = frozenset()
    global_kv_heads: int = 0
    local_kv_heads: int = 0
    global_head_dim: int = 0
    local_head_dim: int = 0
    # MHSP geometry
    hidden: int = 0
    n_qsa: int = 0
    n_gdn: int = 0
    qsa_layers: frozenset[int] = frozenset()
    n_kv_heads: int = 0
    head_dim: int = 0
    idx_hd: int = 0
    idx_kpool: int = 0
    ple_index: int = 0
    hc: int = 0
    gdn_nk: int = 0
    gdn_nv: int = 0
    gdn_dk: int = 0
    gdn_dv: int = 0
    gdn_dconv: int = 0
    ple_conv_k: int = 4
    ple_ngram: int = 3
    vocab: int = 0

    @classmethod
    def bolt_e4b(cls) -> ModelTargetConfig:
        return cls(
            kind="mkkv",
            model_type="gemma4",
            num_layers=24,
            global_layers=frozenset({5, 11, 17, 23}),
            global_kv_heads=2,
            local_kv_heads=2,
            global_head_dim=512,
            local_head_dim=256,
        )

    @classmethod
    def muse_glimmer(cls) -> ModelTargetConfig:
        return cls(
            kind="mkkv",
            model_type="muse_glimmer",
            num_layers=52,
            global_layers=frozenset(i for i in range(52) if i % 4 == 3),
            global_kv_heads=2,
            local_kv_heads=2,
            global_head_dim=128,
            local_head_dim=128,
        )

    @classmethod
    def from_config_dict(
        cls,
        root_cfg: dict[str, Any],
        *,
        qsa_enabled: bool = True,
        looped: bool = False,
        ple_ngram: int = 3,
    ) -> ModelTargetConfig:
        c = root_cfg["text_config"] if isinstance(root_cfg.get("text_config"), dict) else root_cfg
        mt = str(c.get("model_type") or "").strip()
        mt_l = mt.lower()

        if mt_l.startswith("gemma4"):
            nl = int(c.get("num_hidden_layers") or 0)
            ltypes = c.get("layer_types")
            if nl <= 0 or not isinstance(ltypes, list) or len(ltypes) != nl:
                return cls(kind="unsupported", model_type=mt or "gemma4")
            n_shared = int(c.get("num_kv_shared_layers") or 0)
            concrete_nl = nl - n_shared if 0 < n_shared < nl else nl
            hkv = int(c.get("num_key_value_heads") or 0)
            ghkv = int(c.get("num_global_key_value_heads") or hkv)
            dh = int(c.get("head_dim") or 0)
            gdh = int(c.get("global_head_dim") or dh)
            globs = frozenset(i for i in range(concrete_nl) if ltypes[i] == "full_attention")
            if hkv <= 0 or ghkv <= 0 or dh <= 0 or gdh <= 0 or not globs:
                return cls(kind="unsupported", model_type=mt)
            return cls(
                kind="mkkv",
                model_type=mt,
                num_layers=concrete_nl,
                global_layers=globs,
                global_kv_heads=ghkv,
                local_kv_heads=hkv,
                global_head_dim=gdh,
                local_head_dim=dh,
            )

        if mt_l.startswith("muse_glimmer"):
            nl = int(c.get("num_hidden_layers") or 0)
            ltypes = c.get("layer_types")
            if nl <= 0 or not isinstance(ltypes, list) or len(ltypes) != nl:
                return cls(kind="unsupported", model_type=mt or "muse_glimmer")
            hkv = int(c.get("num_key_value_heads") or 0)
            dh = int(c.get("head_dim") or 0)
            globs = frozenset(i for i, lt in enumerate(ltypes) if lt == "full_attention")
            if hkv <= 0 or dh <= 0 or not globs:
                return cls(kind="unsupported", model_type=mt)
            return cls(
                kind="mkkv",
                model_type=mt,
                num_layers=nl,
                global_layers=globs,
                global_kv_heads=hkv,
                local_kv_heads=hkv,
                global_head_dim=dh,
                local_head_dim=dh,
            )

        if (mt_l.startswith("qwen4_exp") or mt_l.startswith("qwen4_moe")) and not looped and qsa_enabled:
            idx_hd = int(c.get("indexer_head_dim") or 0)
            nl = int(c.get("num_hidden_layers") or 0)
            hidden = int(c.get("hidden_size") or 0)
            hkv = int(c.get("num_key_value_heads") or 0)
            dh = int(c.get("head_dim") or 0)
            vocab = int(c.get("vocab_size") or 0)
            if idx_hd <= 0 or nl <= 0 or hidden <= 0 or hkv <= 0 or dh <= 0 or vocab <= 0:
                return cls(kind="unsupported", model_type=mt)
            interval = int(c.get("full_attention_interval") or 4)
            ltypes = c.get("layer_types")
            if isinstance(ltypes, list) and len(ltypes) == nl:
                qsa_l = frozenset(i for i, lt in enumerate(ltypes) if lt != "linear_attention")
            else:
                qsa_l = frozenset(i for i in range(nl) if interval > 0 and (i + 1) % interval == 0)
            ple_ids = c.get("ple_layer_ids")
            ple_idx = int(ple_ids[0]) - 1 if isinstance(ple_ids, list) and ple_ids else 0
            return cls(
                kind="mhsp",
                model_type=mt,
                hidden=hidden,
                num_layers=nl,
                n_qsa=len(qsa_l),
                n_gdn=nl - len(qsa_l),
                qsa_layers=qsa_l,
                n_kv_heads=hkv,
                head_dim=dh,
                idx_hd=idx_hd,
                idx_kpool=int(c.get("indexer_compress_ratio") or 4),
                ple_index=ple_idx,
                hc=int(c.get("hc_count") or 4),
                gdn_nk=int(c.get("linear_num_key_heads") or 0),
                gdn_nv=int(c.get("linear_num_value_heads") or 0),
                gdn_dk=int(c.get("linear_key_head_dim") or 0),
                gdn_dv=int(c.get("linear_value_head_dim") or 0),
                gdn_dconv=int(c.get("linear_conv_kernel_dim") or 0),
                ple_conv_k=int(c.get("ple_conv_kernel_size") or 4),
                ple_ngram=int(c.get("ple_ngram") or ple_ngram),
                vocab=vocab,
            )

        return cls(kind="unsupported", model_type=mt or "unknown")

    @classmethod
    def from_model_dir(cls, model_dir: str | Path | None) -> ModelTargetConfig:
        if model_dir is None:
            return cls(kind="unsupported", model_type="unknown")
        mdir = Path(model_dir)
        try:
            raw_cfg = _read_confined_single_file(mdir, "config.json", _MAX_MANIFEST_BYTES, optional=True)
        except MongrelKvHttpError as exc:
            raise ValueError(f"failed to read model config.json: {exc.message}") from exc
        if raw_cfg is None:
            return cls(kind="unsupported", model_type="unknown")
        try:
            cfg = json.loads(raw_cfg.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"malformed model config.json: {exc}") from exc
        if not isinstance(cfg, dict):
            raise ValueError("model config.json must be a JSON object")
        ple_ngram = 3
        try:
            raw_ng = _read_confined_single_file(mdir, "ngram.json", _MAX_MANIFEST_BYTES, optional=True)
            if raw_ng is not None:
                ng = json.loads(raw_ng.decode("utf-8"))
                if isinstance(ng, dict) and isinstance(ng.get("ngram_size"), int) and not isinstance(ng["ngram_size"], bool):
                    ple_ngram = ng["ngram_size"]
        except Exception:
            pass
        qsa_on = _flag_env("QSA", default=True)
        looped = bool(os.environ.get("LOOP", "").strip())
        return cls.from_config_dict(cfg, qsa_enabled=qsa_on, looped=looped, ple_ngram=ple_ngram)


@dataclass(frozen=True)
class MongrelKvConfig:
    allowed_dirs: tuple[Path, ...] = ()
    target: ModelTargetConfig = ModelTargetConfig()
    expected_base_fingerprint: str | None = None
    expected_is_oscar_rv_folded: bool | None = None
    expected_system_prompt_sha256: str | None = None
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    expected_prefix_token_sha256: str | None = None
    hmac_key_env: str | None = None
    hmac_key_file: str | None = None
    hmac_key: bytes | None = None
    require_manifest: bool = False
    require_checksum: bool = False
    require_system_prompt_sha256: bool = False
    require_base_fingerprint: bool = False
    strict_bolt_geometry: bool = False
    kv4_enabled: bool = False
    state_bf16: bool = False
    allow_sparse_swa: bool = True
    allow_nonzero_pos_offset: bool = False
    max_pages_per_request: int = 16
    max_total_tokens: int = 1_048_576

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs)

    @property
    def manifest_required(self) -> bool:
        return (
            self.require_manifest
            or self.require_checksum
            or self.require_system_prompt_sha256
            or self.require_base_fingerprint
            or self.hmac_key is not None
            or self.expected_system_prompt_sha256 is not None
            or self.expected_base_fingerprint is not None
            or self.expected_is_oscar_rv_folded is not None
        )

    @classmethod
    def from_args(
        cls,
        args,
        *,
        model_dir: str | Path | None = None,
        cuda_state_dtype: str | None = None,
        allow_sparse_swa: bool = True,
        allow_nonzero_pos_offset: bool = False,
    ) -> MongrelKvConfig:
        raw_dirs: list[str] = list(getattr(args, "enable_mongrel_kv_dir", ()) or ())
        if not raw_dirs:
            env_dirs = os.environ.get("INFERD_MONGREL_KV_DIR", "")
            raw_dirs = [d for d in env_dirs.split(":") if d.strip()]
        for d in raw_dirs:
            if not d.strip() or "\x00" in d:
                raise ValueError("--enable-mongrel-kv-dir must be a non-empty path without NUL bytes")
        allowed_dirs = tuple(Path(os.path.expanduser(d)) for d in raw_dirs)

        exp_fp = (
            getattr(args, "mongrel_kv_expected_base_fingerprint", None)
            or os.environ.get("INFERD_MONGREL_KV_EXPECTED_BASE_FP")
            or None
        )
        if exp_fp is not None:
            if not _HEX64.fullmatch(exp_fp):
                raise ValueError("--mongrel-kv-expected-base-fingerprint must be 64 hex chars")
            exp_fp = exp_fp.lower()

        exp_sys = (
            getattr(args, "mongrel_kv_expected_system_prompt_sha256", None)
            or os.environ.get("INFERD_MONGREL_KV_EXPECTED_SYS_SHA")
            or None
        )
        if exp_sys is not None:
            if not _HEX64.fullmatch(exp_sys):
                raise ValueError("--mongrel-kv-expected-system-prompt-sha256 must be 64 hex chars")
            exp_sys = exp_sys.lower()

        hmac_env = (
            getattr(args, "mongrel_kv_hmac_key_env", None)
            or os.environ.get("INFERD_MONGREL_KV_HMAC_KEY_ENV")
            or None
        )
        hmac_file = (
            getattr(args, "mongrel_kv_hmac_key_file", None)
            or os.environ.get("INFERD_MONGREL_KV_HMAC_KEY_FILE")
            or None
        )
        if hmac_env is not None and hmac_file is not None:
            raise ValueError("--mongrel-kv-hmac-key-env and --mongrel-kv-hmac-key-file are mutually exclusive")
        if hmac_env is not None and not _ENV_NAME.fullmatch(hmac_env):
            raise ValueError("--mongrel-kv-hmac-key-env must be a valid environment variable name")

        req_manifest = bool(getattr(args, "mongrel_kv_require_manifest", False)) or _flag_env(
            "INFERD_MONGREL_KV_REQUIRE_MANIFEST"
        )
        req_checksum = bool(getattr(args, "mongrel_kv_require_checksum", False)) or _flag_env(
            "INFERD_MONGREL_KV_REQUIRE_CHECKSUM"
        )
        req_sys = bool(getattr(args, "mongrel_kv_require_system_prompt_sha256", False)) or _flag_env(
            "INFERD_MONGREL_KV_REQUIRE_SYS_SHA"
        )
        req_fp = bool(getattr(args, "mongrel_kv_require_base_fingerprint", False)) or _flag_env(
            "INFERD_MONGREL_KV_REQUIRE_BASE_FP"
        )
        strict_bolt = bool(getattr(args, "mongrel_kv_strict_bolt_geometry", False)) or _flag_env(
            "INFERD_MONGREL_KV_STRICT_BOLT"
        )

        has_policy = any(
            (exp_fp, exp_sys, hmac_env, hmac_file, req_manifest, req_checksum, req_sys, req_fp, strict_bolt)
        )
        if has_policy and not allowed_dirs:
            raise ValueError("MongrelKV policy flags require --enable-mongrel-kv-dir / INFERD_MONGREL_KV_DIR")

        hmac_key: bytes | None = None
        if hmac_env is not None:
            secret = os.environ.get(hmac_env)
            if not secret:
                raise ValueError(f"--mongrel-kv-hmac-key-env {hmac_env} is unset or empty")
            hmac_key = secret.encode("utf-8")
        elif hmac_file is not None:
            hmac_key = _read_hmac_key_file(hmac_file)

        target = ModelTargetConfig()
        exp_oscar: bool | None = None
        if allowed_dirs and model_dir is not None:
            mdir = Path(model_dir)
            target = ModelTargetConfig.from_model_dir(mdir)
            try:
                raw_fp = _read_confined_single_file(mdir, "mindfall_base_fingerprint.json", _MAX_MANIFEST_BYTES, optional=True)
            except MongrelKvHttpError as exc:
                raise ValueError(exc.message) from exc
            if raw_fp is not None:
                mk = _load_sdk()
                try:
                    doc = mk.parse_strict_json_object(raw_fp, "mindfall_base_fingerprint.json")
                except mk.MongrelKVError as exc:
                    raise ValueError(str(exc)) from exc
                schema = doc.get("schema")
                if schema not in mk.SUPPORTED_BASE_FINGERPRINT_SCHEMAS:
                    raise ValueError(f"unsupported mindfall_base_fingerprint.json schema: {schema!r}")
                vo_raw = doc.get("vo_basis_sha256")
                if not isinstance(vo_raw, str) or not _HEX64.fullmatch(vo_raw):
                    raise ValueError("mindfall_base_fingerprint.json missing valid vo_basis_sha256")
                vo = vo_raw.lower()
                if exp_fp is not None and not hmac.compare_digest(exp_fp, vo):
                    raise ValueError(
                        "--mongrel-kv-expected-base-fingerprint disagrees with model mindfall_base_fingerprint.json"
                    )
                exp_fp = vo
                if "is_oscar_rv_folded" in doc and doc["is_oscar_rv_folded"] is not None:
                    if not isinstance(doc["is_oscar_rv_folded"], bool):
                        raise ValueError("mindfall_base_fingerprint.json is_oscar_rv_folded must be a strict boolean")
                    exp_oscar = doc["is_oscar_rv_folded"]

        # Detect effective state_bf16 including Metal --preset fast auto-enabling STATE_BF16 on Qwen4 (qwen35.h:363-365)
        # and CUDA STATE=bf16/fp16 (passed by CUDA serve.py, fn_model.cu:1065-1067).
        preset = (getattr(args, "preset", None) or os.environ.get("INFERD_PRESET") or "").strip().lower()
        if "STATE_BF16" in os.environ:
            st_bf16 = _flag_env("STATE_BF16")
        else:
            st_bf16 = (target.kind == "mhsp" and preset == "fast") or (
                (cuda_state_dtype or "").strip().lower() in ("bf16", "fp16")
            )

        return cls(
            allowed_dirs=allowed_dirs,
            target=target,
            expected_base_fingerprint=exp_fp,
            expected_is_oscar_rv_folded=exp_oscar,
            expected_system_prompt_sha256=exp_sys,
            hmac_key_env=hmac_env,
            hmac_key_file=hmac_file,
            hmac_key=hmac_key,
            require_manifest=req_manifest,
            require_checksum=req_checksum,
            require_system_prompt_sha256=req_sys,
            require_base_fingerprint=req_fp,
            strict_bolt_geometry=strict_bolt,
            kv4_enabled=_flag_env("KV4"),
            state_bf16=st_bf16,
            allow_sparse_swa=allow_sparse_swa,
            allow_nonzero_pos_offset=allow_nonzero_pos_offset,
        )


@dataclass(frozen=True)
class PageSpec:
    path: str = ""
    page_handle: str | None = None
    manifest_path: str | None = None
    raw_path: str | None = None
    pos_offset: int | None = None
    expected_crc32: int | None = None
    expected_sha256: str | None = None
    expected_system_prompt_sha256: str | None = None
    expected_base_fingerprint: str | None = None
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    expected_prefix_token_sha256: str | None = None
    tenant_id: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path}
        for k in (
            "manifest_path",
            "raw_path",
            "pos_offset",
            "expected_crc32",
            "expected_sha256",
            "expected_system_prompt_sha256",
            "expected_base_fingerprint",
            "expected_model_fingerprint",
            "expected_tokenizer_fingerprint",
            "expected_adapter_fingerprint",
            "expected_prefix_token_sha256",
            "tenant_id",
        ):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        return out


@dataclass(frozen=True)
class PreparedMongrelKv:
    format: str
    total_tokens: int
    start_pos: int
    isolation_key: str
    effective_system_prompt_sha256: str
    specs: tuple[PageSpec, ...]
    page_sha256s: tuple[str, ...]
    unpopulated_swa_layers: tuple[int, ...] = ()
    decoded_pages: tuple[Any, ...] = ()

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.total_tokens

    def to_engine_fields(self) -> dict[str, Any]:
        return {
            "no_cache": 1,
            "mongrel_kv": 1,
            "mongrel_kv_prefix_tokens": self.end_pos,
            "mongrel_kv_salt": self.isolation_key,
            "mongrel_kv_sys_sha": self.effective_system_prompt_sha256,
            "mongrel_kv_pages": [sp.to_wire_dict() for sp in self.specs],
        }


def _parse_single_spec(raw: Any, label: str) -> PageSpec:
    if isinstance(raw, str):
        if not raw.strip() or "\x00" in raw:
            raise MongrelKvHttpError(
                400, f"{label} must be a non-empty relative path", "invalid_mongrel_kv_request", label
            )
        return PageSpec(path=raw)
    if not isinstance(raw, dict):
        raise MongrelKvHttpError(
            400, f"{label} must be a path string or page object", "invalid_mongrel_kv_request", label
        )
    unknown = sorted(set(raw.keys()) - _ALLOWED_SPEC_KEYS)
    if unknown:
        raise MongrelKvHttpError(
            400, f"{label} contains unknown key {unknown[0]!r}", "invalid_mongrel_kv_request", label
        )
    path = raw.get("path")
    handle = raw.get("page_handle")
    has_path = path is not None
    has_handle = handle is not None
    if has_path == has_handle:
        raise MongrelKvHttpError(
            400, f"{label} must set exactly one of 'path' or 'page_handle'", "invalid_mongrel_kv_request", label
        )
    clean_path = ""
    clean_handle: str | None = None
    if has_path:
        if not isinstance(path, str) or not path.strip() or "\x00" in path:
            raise MongrelKvHttpError(
                400, f"{label}.path must be a non-empty relative path", "invalid_mongrel_kv_request", label
            )
        clean_path = path
    else:
        clean_handle = _normalize_cache_label(handle, f"{label}.page_handle", allow_default=False)
        if raw.get("manifest_path") is not None or raw.get("raw_path") is not None:
            raise MongrelKvHttpError(
                400,
                f"{label}.page_handle cannot be combined with disk manifest_path or raw_path",
                "invalid_mongrel_kv_request",
                label,
            )

    def opt_str_path(k: str) -> str | None:
        v = raw.get(k)
        if v is None:
            return None
        if not isinstance(v, str) or not v.strip() or "\x00" in v:
            raise MongrelKvHttpError(
                400, f"{label}.{k} must be a non-empty relative path", "invalid_mongrel_kv_request", label
            )
        return v

    def opt_hex64(k: str) -> str | None:
        v = raw.get(k)
        if v is None:
            return None
        return _check_hex64(v, f"{label}.{k}")

    pos_off = raw.get("pos_offset")
    if pos_off is not None:
        if not isinstance(pos_off, int) or isinstance(pos_off, bool) or not (0 <= pos_off <= 0xFFFFFFFF):
            raise MongrelKvHttpError(
                400, f"{label}.pos_offset must be uint32", "invalid_mongrel_kv_request", label
            )
    crc = raw.get("expected_crc32")
    if crc is not None:
        if isinstance(crc, str):
            t = crc.strip().lower().removeprefix("0x")
            if not re.fullmatch(r"[0-9a-f]{1,8}", t):
                raise MongrelKvHttpError(
                    400, f"{label}.expected_crc32 must be uint32 or 8-hex", "invalid_mongrel_kv_request", label
                )
            crc = int(t, 16)
        elif not isinstance(crc, int) or isinstance(crc, bool) or not (0 <= crc <= 0xFFFFFFFF):
            raise MongrelKvHttpError(
                400, f"{label}.expected_crc32 must be uint32", "invalid_mongrel_kv_request", label
            )
    tenant = raw.get("tenant_id")
    if tenant is not None:
        tenant = _normalize_cache_label(tenant, f"{label}.tenant_id", allow_default=False)
    return PageSpec(
        path=clean_path,
        page_handle=clean_handle,
        manifest_path=opt_str_path("manifest_path"),
        raw_path=opt_str_path("raw_path"),
        pos_offset=pos_off,
        expected_crc32=crc,
        expected_sha256=opt_hex64("expected_sha256"),
        expected_system_prompt_sha256=opt_hex64("expected_system_prompt_sha256"),
        expected_base_fingerprint=opt_hex64("expected_base_fingerprint"),
        expected_model_fingerprint=opt_hex64("expected_model_fingerprint"),
        expected_tokenizer_fingerprint=opt_hex64("expected_tokenizer_fingerprint"),
        expected_adapter_fingerprint=opt_hex64("expected_adapter_fingerprint"),
        expected_prefix_token_sha256=opt_hex64("expected_prefix_token_sha256"),
        tenant_id=tenant,
    )


def parse_page_specs(body: dict[str, Any], *, max_pages: int = 16) -> tuple[PageSpec, ...]:
    s = body.get("mongrel_kv_page")
    m = body.get("mongrel_kv_pages")
    if s is not None and m is not None:
        raise MongrelKvHttpError(
            400,
            "mongrel_kv_page and mongrel_kv_pages are mutually exclusive",
            "invalid_mongrel_kv_request",
            "mongrel_kv_page",
        )
    if s is not None:
        return (_parse_single_spec(s, "mongrel_kv_page"),)
    if not isinstance(m, list) or not m or len(m) > max_pages:
        raise MongrelKvHttpError(
            400,
            f"mongrel_kv_pages must be a non-empty array of at most {max_pages} specs",
            "invalid_mongrel_kv_request",
            "mongrel_kv_pages",
        )
    specs = tuple(_parse_single_spec(x, f"mongrel_kv_pages[{i}]") for i, x in enumerate(m))
    if len({sp.tenant_id for sp in specs}) > 1:
        raise MongrelKvHttpError(
            400,
            "composed mongrel_kv_pages must share an identical tenant_id",
            "mongrel_kv_security_error",
            "mongrel_kv_pages",
        )
    return specs


def extract_effective_system_prompt_sha256(body: dict[str, Any]) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise MongrelKvHttpError(
            400, "messages must be a list when using MongrelKV", "invalid_mongrel_kv_request", "messages"
        )
    parts: list[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise MongrelKvHttpError(400, f"messages[{idx}] must be an object", "invalid_mongrel_kv_request")
        if msg.get("role") not in ("system", "developer"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for p_idx, part in enumerate(content):
                if (
                    not isinstance(part, dict)
                    or part.get("type") != "text"
                    or not isinstance(part.get("text"), str)
                    or any(k in part for k in _MEDIA_KEYS)
                ):
                    raise MongrelKvHttpError(
                        400,
                        f"non-text content in system/developer message at messages[{idx}].content[{p_idx}] "
                        "is forbidden with MongrelKV",
                        "invalid_mongrel_kv_request",
                        "messages",
                    )
                parts.append(part["text"])
        else:
            raise MongrelKvHttpError(
                400,
                f"system/developer content at messages[{idx}] must be text when using MongrelKV",
                "invalid_mongrel_kv_request",
                "messages",
            )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def reject_unsupported_endpoint(config: MongrelKvConfig, body: dict[str, Any], endpoint: str) -> None:
    """Fail closed on /v1/completions and /v1/contexts whenever MongrelKV fields appear."""
    if not has_mongrel_kv_fields(body):
        return
    if not config.enabled:
        raise MongrelKvHttpError(
            400,
            "MongrelKV page loading is disabled; pass --enable-mongrel-kv-dir",
            "mongrel_kv_disabled",
            "mongrel_kv_page",
        )
    raise MongrelKvHttpError(
        400,
        f"MongrelKV injection is forbidden on {endpoint}; use /v1/chat/completions",
        "invalid_mongrel_kv_request",
        "mongrel_kv_page",
    )


def _reject_zero_budget(val: Any, label: str) -> None:
    if val is not None:
        if isinstance(val, bool) or not isinstance(val, int) or val != 0:
            raise MongrelKvHttpError(
                400, f"{label} must be 0 or omitted with MongrelKV injection", "invalid_mongrel_kv_request"
            )


def _reject_effort_val(val: Any, label: str) -> None:
    if val is not None:
        if not isinstance(val, str) or val.strip().lower() not in ("none", "off"):
            raise MongrelKvHttpError(
                400, f"{label} other than 'none' cannot be combined with MongrelKV injection", "invalid_mongrel_kv_request"
            )


def _reject_thinking_obj(val: Any, label: str, *, allow_reasoning_keys: bool = False) -> None:
    if val is None or val is False:
        return
    if isinstance(val, str):
        if val.strip().lower() in ("disabled", "none", "off"):
            return
        raise MongrelKvHttpError(
            400, f"{label} cannot enable thinking with MongrelKV injection", "invalid_mongrel_kv_request"
        )
    if isinstance(val, dict):
        if not val:
            raise MongrelKvHttpError(
                400, f"{label} cannot be an empty object with MongrelKV injection", "invalid_mongrel_kv_request"
            )
        allowed = _ALLOWED_REASONING_DICT_KEYS if allow_reasoning_keys else _ALLOWED_THINKING_DICT_KEYS
        unknown = sorted(set(val.keys()) - allowed)
        if unknown:
            raise MongrelKvHttpError(
                400,
                f"{label} contains unsupported/active key {unknown[0]!r} with MongrelKV injection",
                "invalid_mongrel_kv_request",
            )
        t = val.get("type")
        if t is not None and (not isinstance(t, str) or t.strip().lower() not in ("disabled", "none", "off")):
            raise MongrelKvHttpError(
                400, f"{label}.type must be 'disabled' with MongrelKV injection", "invalid_mongrel_kv_request"
            )
        if allow_reasoning_keys:
            _reject_effort_val(val.get("effort"), f"{label}.effort")
            if val.get("summary") not in (None, False, "none", "off"):
                raise MongrelKvHttpError(
                    400, f"{label}.summary cannot be combined with MongrelKV injection", "invalid_mongrel_kv_request"
                )
        for bk in ("budget_tokens", "max_tokens", "thinking_budget", "thinking_token_budget", "reasoning_budget"):
            _reject_zero_budget(val.get(bk), f"{label}.{bk}")
        return
    raise MongrelKvHttpError(
        400, f"{label} must be false/disabled or omitted with MongrelKV injection", "invalid_mongrel_kv_request"
    )


def _validate_scope_thinking_fields(scope: dict[str, Any], prefix: str) -> None:
    """Validate a single dict (body or inferd block) independently so neither can shadow/mask the other."""
    for field in ("enable_thinking", "preserve_thinking"):
        val = scope.get(field)
        if val is not None and val is not False:
            raise MongrelKvHttpError(
                400, f"{prefix}{field} must be false or omitted with MongrelKV injection", "invalid_mongrel_kv_request"
            )
    for field in _THINKING_BUDGET_KEYS:
        _reject_zero_budget(scope.get(field), f"{prefix}{field}")
    _reject_effort_val(scope.get("effort"), f"{prefix}effort")
    _reject_effort_val(scope.get("reasoning_effort"), f"{prefix}reasoning_effort")
    _reject_thinking_obj(scope.get("thinking"), f"{prefix}thinking", allow_reasoning_keys=False)
    _reject_thinking_obj(scope.get("thinking_mode"), f"{prefix}thinking_mode", allow_reasoning_keys=False)
    _reject_thinking_obj(scope.get("reasoning"), f"{prefix}reasoning", allow_reasoning_keys=True)
    oc = scope.get("output_config")
    if oc is not None:
        if not isinstance(oc, dict):
            raise MongrelKvHttpError(400, f"{prefix}output_config must be an object", "invalid_mongrel_kv_request")
        _reject_effort_val(oc.get("effort"), f"{prefix}output_config.effort")


def _reject_thinking_and_policy_fields(body: dict[str, Any], inferd_block: dict[str, Any] | None) -> None:
    # Validate top-level body and inferd block independently (zero shadowing!).
    _validate_scope_thinking_fields(body, "")
    if inferd_block is not None:
        _validate_scope_thinking_fields(inferd_block, "inferd.")

    for scope, prefix in ((body, ""), (inferd_block or {}, "inferd.")):
        if scope.get("context") is not None:
            raise MongrelKvHttpError(
                400, f"{prefix}context cannot be combined with MongrelKV injection", "invalid_mongrel_kv_request", "inferd.context"
            )
        if scope.get("session") is not None:
            raise MongrelKvHttpError(
                400, f"{prefix}session cannot be combined with MongrelKV injection", "invalid_mongrel_kv_request", "inferd.session"
            )
        if scope.get("cache") == "keep":
            raise MongrelKvHttpError(
                400,
                f"{prefix}cache='keep' is forbidden with MongrelKV injection (prefix cache & SSD tier must stay isolated)",
                "invalid_mongrel_kv_request",
                "inferd.cache",
            )
        jr = scope.get("json_retries")
        if jr is not None:
            if isinstance(jr, bool) or not isinstance(jr, int) or jr != 0:
                raise MongrelKvHttpError(
                    400,
                    f"{prefix}json_retries > 0 cannot be combined with MongrelKV injection",
                    "invalid_mongrel_kv_request",
                    "json_retries",
                )

    for multi_k in ("n", "best_of"):
        val = body.get(multi_k)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or val != 1:
                raise MongrelKvHttpError(
                    400, f"{multi_k} must be 1 or omitted with MongrelKV injection", "invalid_mongrel_kv_request", multi_k
                )
    if body.get("continue_final_message"):
        raise MongrelKvHttpError(
            400, "continue_final_message cannot be combined with MongrelKV injection", "invalid_mongrel_kv_request"
        )
    if body.get("truncate_prompt_tokens") is not None:
        raise MongrelKvHttpError(
            400, "truncate_prompt_tokens cannot be combined with MongrelKV injection", "invalid_mongrel_kv_request"
        )

    ctk = body.get("chat_template_kwargs")
    if ctk is not None:
        if not isinstance(ctk, dict):
            raise MongrelKvHttpError(400, "chat_template_kwargs must be an object", "invalid_mongrel_kv_request")
        _validate_scope_thinking_fields(ctk, "chat_template_kwargs.")

    extra = body.get("extra_body")
    if extra is not None:
        if not isinstance(extra, dict):
            raise MongrelKvHttpError(400, "extra_body must be an object", "invalid_mongrel_kv_request")
        _validate_scope_thinking_fields(extra, "extra_body.")
        extra_ctk = extra.get("chat_template_kwargs")
        if extra_ctk is not None:
            if not isinstance(extra_ctk, dict):
                raise MongrelKvHttpError(400, "extra_body.chat_template_kwargs must be an object", "invalid_mongrel_kv_request")
            _validate_scope_thinking_fields(extra_ctk, "extra_body.chat_template_kwargs.")


_MKKV_HEADER_STRUCT = struct.Struct("<4sHBBHHIHH")
_MKKV_V1_DESC_STRUCT = struct.Struct("<HHBBIIII")
_MKKV_V2_DESC_STRUCT = struct.Struct("<HHBBBBIIII")
_BF16_SCAN_CHUNK_ELEMS = 1 << 20  # 2 MiB L2-friendly scan window
_EMPTY_F32_CACHE: Any = None


def _empty_f32_array():
    global _EMPTY_F32_CACHE
    if _EMPTY_F32_CACHE is None:
        import numpy as np

        arr = np.empty((0,), dtype=np.float32)
        arr.flags.writeable = False
        _EMPTY_F32_CACHE = arr
    return _EMPTY_F32_CACHE


def _validate_mkkv_tensor_wire(
    data: bytes,
    mv: memoryview,
    d_start: int,
    d_len: int,
    s_start: int,
    s_len: int,
    lq: Any,
    mk: Any,
    np: Any,
) -> None:
    """Validate MKKV tensor finiteness and canonicality directly on wire bytes (zero FP32 unpack)."""
    if lq == mk.KvQuantKind.BF16:
        u16 = np.frombuffer(mv[d_start : d_start + d_len], dtype="<u2")
        mask = np.uint16(0x7F80)
        n = u16.size
        for off in range(0, n, _BF16_SCAN_CHUNK_ELEMS):
            chunk = u16[off : off + _BF16_SCAN_CHUNK_ELEMS]
            if np.any((chunk & mask) == mask):
                raise mk.MongrelKVValidationError("BF16 payload contains non-finite value")
        return

    scales_u16 = np.frombuffer(mv[s_start : s_start + s_len], dtype="<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise mk.MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
    if lq == mk.KvQuantKind.INT8_G32:
        if np.any((scales_u16 & np.uint16(0x8000)) != 0):
            raise mk.MongrelKVValidationError("MKKV int8_g32 contains negative FP16 scale")
        if data.find(b"\x80", d_start, d_start + d_len) != -1:
            raise mk.MongrelKVValidationError("MKKV int8_g32 contains non-canonical quantized value -128")
        if not np.all(scales_u16):
            zero_idx = np.flatnonzero(scales_u16 == 0)
            q_i8 = np.frombuffer(mv[d_start : d_start + d_len], dtype=np.int8).reshape(-1, 32)
            if np.any(q_i8[zero_idx]):
                raise mk.MongrelKVValidationError(
                    "MKKV int8_g32 has zero scale with non-zero quantized element"
                )


def _resolve_sdk_max_blob_bytes(mk: Any) -> int:
    fn = getattr(mk, "resolve_max_blob_bytes", None)
    return int(fn()) if callable(fn) else int(mk.MAX_MONGREL_KV_BLOB_BYTES)


def _resolve_sdk_max_decoded_bytes(mk: Any) -> int:
    fn = getattr(mk, "resolve_max_decoded_bytes", None)
    return int(fn()) if callable(fn) else int(mk.MAX_DECODED_BYTES)


def _validate_mkkv_no_f32_decode(blob: bytes, mk: Any, *, strict_bolt_geometry: bool = False) -> Any:
    """Parse and validate MKKV v1/v2 wire bytes with full v1.0.0 parity and zero FP32 tensor unpack."""
    import numpy as np

    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise mk.MongrelKVValidationError("MKKV payload must be bytes")
    data = blob if isinstance(blob, bytes) else bytes(blob)
    max_blob = _resolve_sdk_max_blob_bytes(mk)
    max_decoded = _resolve_sdk_max_decoded_bytes(mk)
    if len(data) > max_blob:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if len(data) > hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {len(data)} to override"
        )
        raise mk.MongrelKVValidationError(
            f"MKKV blob length {len(data)} exceeds {max_blob} bytes ({hint})"
        )
    if len(data) < mk.MKKV_HEADER_BYTES:
        raise mk.MongrelKVValidationError(
            f"MKKV blob truncated: {len(data)} < {mk.MKKV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = _MKKV_HEADER_STRUCT.unpack_from(data, 0)
    if magic != mk.MKKV_MAGIC:
        raise mk.MongrelKVValidationError(f"MKKV magic mismatch: got {magic!r}, expected {mk.MKKV_MAGIC!r}")
    if flags != 0:
        raise mk.MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    if scope_id not in mk.WIRE_ID_TO_SCOPE:
        raise mk.MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
    scope = mk.WIRE_ID_TO_SCOPE[scope_id]
    exp_layers = mk.SCOPE_LAYERS[scope]
    if n_layers != len(exp_layers):
        raise mk.MongrelKVValidationError(
            f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
        )
    if n_tokens == 0 or n_kv_heads == 0:
        raise mk.MongrelKVValidationError(f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}")
    if strict_bolt_geometry and n_kv_heads != mk.BOLT_KV_HEADS:
        raise mk.MongrelKVValidationError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({mk.BOLT_KV_HEADS})"
        )

    if version == mk.MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = mk.KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise mk.MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = mk.MKKV_V1_LAYER_DESC_BYTES
    elif version == mk.MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = mk.KvQuantKind.BF16
        if quant_byte != mk.MKKV_QUANT_MIXED_V2:
            raise mk.MongrelKVValidationError(f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF")
        if group_size != 0:
            raise mk.MongrelKVValidationError(f"MKKV v2 header group_size ({group_size}) must be 0")
        desc_size = mk.MKKV_V2_LAYER_DESC_BYTES
    else:
        raise mk.MongrelKVValidationError(f"Unsupported MKKV version {version} (expected 1 or 2)")

    pos = mk.MKKV_HEADER_BYTES
    specs: list[tuple[int, int, bool, Any, int, int, int, int, int, int, int, int]] = []
    total_decoded_bytes = 0
    data_len = len(data)
    for idx, exp_lid in enumerate(exp_layers):
        if pos + desc_size > data_len:
            raise mk.MongrelKVValidationError(f"MKKV truncated layer descriptor at index {idx}")
        exp_glob = mk.is_global_layer(exp_lid)
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = _MKKV_V1_DESC_STRUCT.unpack_from(data, pos)
            if is_glob_b > 1:
                raise mk.MongrelKVValidationError(f"MKKV v1 invalid is_global byte {is_glob_b}")
            if res != 0:
                raise mk.MongrelKVValidationError(f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}")
            if (is_glob_b == 1) != exp_glob:
                raise mk.MongrelKVValidationError(
                    f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
                )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = _MKKV_V2_DESC_STRUCT.unpack_from(
                data, pos
            )
            lq = mk.KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise mk.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise mk.MongrelKVValidationError(f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})")
        pos += desc_size

        if lid != exp_lid:
            raise mk.MongrelKVValidationError(
                f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
            )
        if strict_bolt_geometry:
            exp_hd = mk.BOLT_GLOBAL_HEAD_DIM if exp_glob else mk.BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise mk.MongrelKVValidationError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}"
                )
        if hd == 0 or hd > mk.MAX_HEAD_DIM:
            raise mk.MongrelKVValidationError(f"Invalid MKKV head_dim {hd} (must be in 1..={mk.MAX_HEAD_DIM})")
        n_el = n_tokens * n_kv_heads * hd
        if lq == mk.KvQuantKind.BF16:
            exp_data_len, exp_scales_len = n_el * 2, 0
        else:
            if hd % 32 != 0:
                raise mk.MongrelKVValidationError(f"MKKV {lq.label} head_dim ({hd}) must be a multiple of 32")
            exp_scales_len = (n_el // 32) * 2
            if lq == mk.KvQuantKind.INT8_G32:
                exp_data_len = n_el
            elif lq == mk.KvQuantKind.INT4_G32:
                if n_el % 2 != 0:
                    raise mk.MongrelKVValidationError("MKKV int4_g32 element count must be even")
                exp_data_len = n_el // 2
            else:
                raise mk.MongrelKVValidationError(f"Unsupported MKKV quant kind {lq!r}")
        if k_len != exp_data_len or v_len != exp_data_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > data_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        total_decoded_bytes += n_el * 8
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len
        specs.append((lid, hd, exp_glob, lq, k_start, k_len, v_start, v_len, ks_start, ks_len, vs_start, vs_len))

    if pos != data_len:
        raise mk.MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {data_len - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > max_decoded:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_decoded_bytes > hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded_bytes} to override"
        )
        raise mk.MongrelKVValidationError(
            f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded} bytes ({hint})"
        )

    mv = memoryview(data)
    empty_f32 = _empty_f32_array()
    layers: list[Any] = []
    for lid, hd, is_glob, lq, ks, kl, vs, vl, kss, ksl, vss, vsl in specs:
        _validate_mkkv_tensor_wire(data, mv, ks, kl, kss, ksl, lq, mk, np)
        _validate_mkkv_tensor_wire(data, mv, vs, vl, vss, vsl, lq, mk, np)
        layers.append(
            mk.MongrelKVLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=is_glob,
                quant=lq,
                k=empty_f32,
                v=empty_f32,
            )
        )

    return mk.MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
    )


def _parse_mongrelkv_page_fast(blob: bytes, mk: Any, *, strict_bolt_geometry: bool = False) -> Any:
    """Zero-dequant metadata + wire-validated parser for MKKV (incl. scope_id=8), MHSP, and CHSP.

    Eliminates Python+C++ double CPU FP32 decode (I6) while preserving full wire numeric validation,
    256 MiB decompression-bomb ceiling enforcement, and MHSP tok_hist SHA-256 checks.
    """
    parse_meta = getattr(mk, "parse_mongrelkv_page_metadata", None)
    if callable(parse_meta):
        return parse_meta(
            blob,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=True,
        )
    if isinstance(blob, (bytes, bytearray, memoryview)) and len(blob) >= 4 and bytes(blob[:4]) == mk.MKKV_MAGIC:
        return _validate_mkkv_no_f32_decode(blob, mk, strict_bolt_geometry=strict_bolt_geometry)
    return mk.parse_mongrelkv_page(
        blob,
        strict_bolt_geometry=strict_bolt_geometry,
        decode_tensors=False,
        decode_recurrent_states=False,
        validate_numeric=True,
    )


def _validate_strict_bolt_geometry_on_page(page: Any, mk: Any) -> None:
    """Check strict Bolt E4B geometry on an already-parsed cached page in O(n_layers)."""
    if not isinstance(page, mk.MongrelKVPage):
        return
    if page.scope == "generic_global":
        raise MongrelKvHttpError(
            400,
            "MKKV scope 'generic_global' (scope_id=8) is rejected under strict_bolt_geometry=True",
            "invalid_mongrel_kv_page",
        )
    if page.n_kv_heads != mk.BOLT_KV_HEADS:
        raise MongrelKvHttpError(
            400,
            f"MKKV n_kv_heads ({page.n_kv_heads}) does not match Bolt E4B ({mk.BOLT_KV_HEADS})",
            "invalid_mongrel_kv_page",
        )
    for layer in page.layers:
        exp_hd = mk.BOLT_GLOBAL_HEAD_DIM if layer.is_global else mk.BOLT_LOCAL_HEAD_DIM
        if layer.head_dim != exp_hd:
            raise MongrelKvHttpError(
                400,
                f"MKKV layer {layer.layer_id} head_dim ({layer.head_dim}) != expected Bolt E4B {exp_hd}",
                "invalid_mongrel_kv_page",
            )


def _estimate_page_expanded_bytes(mk: Any, page: Any) -> int:
    if page is None:
        return 0
    fn = getattr(mk, "estimate_parsed_page_expanded_bytes", None)
    if callable(fn):
        return max(0, int(fn(page)))
    return 0


class _DigestMetadataCache:
    """TOCTOU-safe bounded LRU cache keyed strictly by cryptographic (blob, manifest, raw) digests."""

    def __init__(self, max_entries: int = 256, max_bytes: int = 64 * 1024 * 1024) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: dict[Any, tuple[Any, int]] = {}
        self._order: list[Any] = []
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: Any) -> Any | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self._order = [k for k in self._order if k != key]
            self._order.append(key)
            self.hits += 1
            return item[0]

    def put(self, key: Any, val: Any, nbytes: int) -> None:
        sz = max(0, int(nbytes))
        with self._lock:
            if self._max_entries <= 0 or self._max_bytes <= 0 or sz > self._max_bytes:
                return
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev[1]
                self._order = [k for k in self._order if k != key]
            while self._order and (
                len(self._entries) >= self._max_entries or self._total_bytes + sz > self._max_bytes
            ):
                oldest = self._order.pop(0)
                rem = self._entries.pop(oldest, None)
                if rem is not None:
                    self._total_bytes -= rem[1]
            self._entries[key] = (val, sz)
            self._order.append(key)
            self._total_bytes += sz

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._order.clear()
            self._total_bytes = 0
            self.hits = 0
            self.misses = 0


_DIGEST_META_CACHE = _DigestMetadataCache()


def _verify_hybrid_envelope_and_manifest(
    mk,
    config: MongrelKvConfig,
    sp: PageSpec,
    page: Any,
    manifest: dict[str, Any] | None,
    *,
    tok_hist_verified: bool = False,
) -> None:
    if manifest is not None and manifest.get("captured_token_origin") not in (None, 0):
        raise MongrelKvHttpError(
            400,
            f"hybrid manifest captured_token_origin must be 0 or null, got {manifest.get('captured_token_origin')!r}",
            "mongrel_kv_security_error",
        )
    env = page.envelope
    for label, actual, expected in (
        ("model_fingerprint", env.model_fingerprint.hex(), config.expected_model_fingerprint),
        ("model_fingerprint", env.model_fingerprint.hex(), sp.expected_model_fingerprint),
        ("tokenizer_fingerprint", env.tokenizer_fingerprint.hex(), config.expected_tokenizer_fingerprint),
        ("tokenizer_fingerprint", env.tokenizer_fingerprint.hex(), sp.expected_tokenizer_fingerprint),
        ("adapter_fingerprint", env.adapter_fingerprint.hex(), config.expected_adapter_fingerprint),
        ("adapter_fingerprint", env.adapter_fingerprint.hex(), sp.expected_adapter_fingerprint),
        ("prefix_token_sha256", env.prefix_token_sha256.hex(), config.expected_prefix_token_sha256),
        ("prefix_token_sha256", env.prefix_token_sha256.hex(), sp.expected_prefix_token_sha256),
    ):
        if expected is not None:
            want = _check_hex64(expected, f"expected_{label}", "mongrel_kv_security_error")
            if not hmac.compare_digest(actual, want):
                raise MongrelKvHttpError(400, f"hybrid envelope {label} mismatch", "mongrel_kv_security_error")
    if manifest is not None and manifest.get("prefix_token_sha256") is not None:
        want_pt = _check_hex64(manifest["prefix_token_sha256"], "manifest.prefix_token_sha256", "mongrel_kv_security_error")
        if not hmac.compare_digest(env.prefix_token_sha256.hex(), want_pt):
            raise MongrelKvHttpError(
                400, "hybrid manifest prefix_token_sha256 disagrees with envelope", "mongrel_kv_security_error"
            )
    if not tok_hist_verified and isinstance(page, mk.Qwen4StatePage) and env.n_pos > 0:
        import numpy as np

        tok_bytes = np.ascontiguousarray(page.tok_hist, dtype="<i4").tobytes()
        if not hmac.compare_digest(hashlib.sha256(tok_bytes).hexdigest(), env.prefix_token_sha256.hex()):
            raise MongrelKvHttpError(
                400, "MHSP prefix_token_sha256 disagrees with SHA256(le32(tok_hist))", "invalid_mongrel_kv_page"
            )


def _load_and_verify_single(
    mk,
    config: MongrelKvConfig,
    sp: PageSpec,
    eff_sys_sha: str,
    page_store: MongrelKvPageStore | None = None,
) -> tuple[Any, PageSpec]:
    if sp.expected_system_prompt_sha256 and not hmac.compare_digest(sp.expected_system_prompt_sha256, eff_sys_sha):
        raise MongrelKvHttpError(
            400, "request expected_system_prompt_sha256 disagrees with system prompt", "mongrel_kv_security_error"
        )

    raw_blob: bytes | None = None
    manifest_bytes: bytes | None = None
    raw_sidecar_bytes: bytes | None = None
    manifest_label = ""
    resolved_sp = sp
    cached_entry: CachedPageEntry | None = None

    if sp.page_handle is not None:
        if page_store is None:
            raise MongrelKvHttpError(
                400, "MongrelKV page cache is not enabled on this server", "mongrel_kv_disabled"
            )
        cached_entry = page_store.get(sp.tenant_id or "", sp.page_handle)
        raw_blob = cached_entry.blob
        resolved_sp = PageSpec(
            path=cached_entry.materialized_relpath or f"cached:{sp.page_handle}",
            page_handle=sp.page_handle,
            pos_offset=sp.pos_offset,
            expected_crc32=sp.expected_crc32,
            expected_sha256=sp.expected_sha256 or cached_entry.sha256,
            expected_system_prompt_sha256=sp.expected_system_prompt_sha256,
            expected_base_fingerprint=sp.expected_base_fingerprint,
            expected_model_fingerprint=sp.expected_model_fingerprint,
            expected_tokenizer_fingerprint=sp.expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=sp.expected_adapter_fingerprint,
            expected_prefix_token_sha256=sp.expected_prefix_token_sha256,
            tenant_id=sp.tenant_id,
        )
    else:
        # Descriptor-pinned single-read confined load (zero TOCTOU, symlinked allowlist roots supported).
        _validate_confined_rel_parts(sp.path)
        for root in config.allowed_dirs:
            try:
                parent_fd, leaf = _open_confined_parent_dirfd(root, sp.path)
            except FileNotFoundError:
                continue
            max_blob = _resolve_sdk_max_blob_bytes(mk)
            try:
                try:
                    raw_blob = _read_confined_leaf(
                        parent_fd, leaf, max_blob, sp.path, optional=False
                    )
                except FileNotFoundError:
                    continue
                stem = Path(leaf).stem
                if sp.manifest_path is None:
                    manifest_bytes = _read_confined_leaf(
                        parent_fd, f"{stem}.manifest.json", _MAX_MANIFEST_BYTES, f"{stem}.manifest.json", optional=True
                    )
                    manifest_label = f"{stem}.manifest.json"
                    if manifest_bytes is None:
                        manifest_bytes = _read_confined_leaf(
                            parent_fd, f"{leaf}.manifest.json", _MAX_MANIFEST_BYTES, f"{leaf}.manifest.json", optional=True
                        )
                        manifest_label = f"{leaf}.manifest.json"
                if sp.raw_path is None:
                    raw_sidecar_bytes = _read_confined_leaf(
                        parent_fd, f"{stem}.raw", max_blob, f"{stem}.raw", optional=True
                    )
                    if raw_sidecar_bytes is None:
                        raw_sidecar_bytes = _read_confined_leaf(
                            parent_fd, f"{leaf}.raw", max_blob, f"{leaf}.raw", optional=True
                        )
                break
            finally:
                os.close(parent_fd)

        if raw_blob is None:
            raise MongrelKvHttpError(
                400, f"MongrelKV page not found inside configured allowlist: {sp.path}", "mongrel_kv_security_error"
            )
        if sp.manifest_path is not None:
            manifest_bytes = _read_confined_across_dirs(config.allowed_dirs, sp.manifest_path, _MAX_MANIFEST_BYTES)
            manifest_label = sp.manifest_path
        if sp.raw_path is not None:
            raw_sidecar_bytes = _read_confined_across_dirs(config.allowed_dirs, sp.raw_path, _resolve_sdk_max_blob_bytes(mk))

    # Compute cryptographic digests once (or reuse cached page_handle digests) for
    # TOCTOU-safe metadata caching AND mandatory IPC (expected_sha256, expected_crc32) pinning (I3).
    if cached_entry is not None:
        blob_sha256 = cached_entry.sha256
        if page_store is not None and sp.page_handle is not None:
            blob_crc32 = page_store.get_crc32(sp.tenant_id or "", sp.page_handle, cached_entry)
        else:
            blob_crc32 = (
                cached_entry.crc32 if cached_entry.crc32 is not None else (zlib.crc32(raw_blob) & 0xFFFFFFFF)
            )
    else:
        blob_sha256 = hashlib.sha256(raw_blob).hexdigest()
        blob_crc32 = zlib.crc32(raw_blob) & 0xFFFFFFFF

    if sp.expected_sha256 is not None and not hmac.compare_digest(blob_sha256, sp.expected_sha256):
        raise MongrelKvHttpError(400, "MongrelKV payload SHA-256 mismatch", "mongrel_kv_security_error")
    if sp.expected_crc32 is not None and blob_crc32 != sp.expected_crc32:
        raise MongrelKvHttpError(400, "MongrelKV payload CRC32 mismatch", "mongrel_kv_security_error")

    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest() if manifest_bytes is not None else ""
    raw_sidecar_sha = hashlib.sha256(raw_sidecar_bytes).hexdigest() if raw_sidecar_bytes is not None else ""

    # Delegate strict JSON parsing directly to canonical mongrelkv.parse_strict_json_object.
    manifest: dict[str, Any] | None = None
    digest_cache_key: Any = None
    if cached_entry is not None and cached_entry.parsed_page is not None:
        page = cached_entry.parsed_page
        if config.strict_bolt_geometry and not cached_entry.strict_bolt_geometry:
            _validate_strict_bolt_geometry_on_page(page, mk)
        if manifest_bytes is not None:
            try:
                manifest = mk.parse_strict_json_object(manifest_bytes, manifest_label)
            except mk.MongrelKVError as exc:
                raise _map_sdk_error(mk, exc) from exc
    else:
        digest_cache_key = (
            blob_sha256,
            blob_crc32,
            manifest_sha,
            raw_sidecar_sha,
            config.strict_bolt_geometry,
        )
        cached_meta = _DIGEST_META_CACHE.get(digest_cache_key)
        if cached_meta is not None:
            page, manifest = cached_meta
        else:
            if manifest_bytes is not None:
                try:
                    manifest = mk.parse_strict_json_object(manifest_bytes, manifest_label)
                except mk.MongrelKVError as exc:
                    raise _map_sdk_error(mk, exc) from exc
            try:
                page = _parse_mongrelkv_page_fast(
                    raw_blob, mk, strict_bolt_geometry=config.strict_bolt_geometry
                )
            except mk.MongrelKVError as exc:
                raise _map_sdk_error(mk, exc) from exc

    need_man = (
        config.manifest_required
        or sp.expected_system_prompt_sha256 is not None
        or sp.expected_base_fingerprint is not None
    )
    if need_man and manifest is None:
        raise MongrelKvHttpError(
            400, "MongrelKV policy requires a verified .manifest.json sidecar", "mongrel_kv_security_error"
        )

    if manifest is not None:
        vsec_kw: dict[str, Any] = {
            "manifest": manifest,
            "raw_sidecar_bytes": raw_sidecar_bytes,
            "expected_crc32": None,
            "expected_sha256": sp.expected_sha256,
            "expected_system_prompt_sha256": config.expected_system_prompt_sha256 or sp.expected_system_prompt_sha256,
            "expected_base_fingerprint": config.expected_base_fingerprint or sp.expected_base_fingerprint,
            "hmac_key": config.hmac_key,
            "current_unix_ts": int(time.time()),
        }
        try:
            blob_sha256, blob_crc32 = mk.verify_page_security(
                raw_blob,
                page,
                precomputed_sha256=blob_sha256,
                precomputed_crc32=blob_crc32,
                **vsec_kw,
            )
        except TypeError:
            try:
                blob_sha256, blob_crc32 = mk.verify_page_security(raw_blob, page, **vsec_kw)
            except mk.MongrelKVError as exc:
                raise _map_sdk_error(mk, exc) from exc
        except mk.MongrelKVError as exc:
            raise _map_sdk_error(mk, exc) from exc

    if digest_cache_key is not None:
        meta_mem = (
            512
            + (len(manifest_bytes) if manifest_bytes is not None else 0)
            + _estimate_page_expanded_bytes(mk, page)
        )
        _DIGEST_META_CACHE.put(digest_cache_key, (page, manifest), meta_mem)

    # Always pin both cryptographic digests (sha256, crc32) onto the IPC PageSpec sent to C++/CUDA engines (I3).
    resolved_sp = PageSpec(
        path=resolved_sp.path,
        page_handle=resolved_sp.page_handle,
        manifest_path=resolved_sp.manifest_path,
        raw_path=resolved_sp.raw_path,
        pos_offset=resolved_sp.pos_offset,
        expected_crc32=blob_crc32,
        expected_sha256=blob_sha256,
        expected_system_prompt_sha256=resolved_sp.expected_system_prompt_sha256,
        expected_base_fingerprint=resolved_sp.expected_base_fingerprint,
        expected_model_fingerprint=resolved_sp.expected_model_fingerprint,
        expected_tokenizer_fingerprint=resolved_sp.expected_tokenizer_fingerprint,
        expected_adapter_fingerprint=resolved_sp.expected_adapter_fingerprint,
        expected_prefix_token_sha256=resolved_sp.expected_prefix_token_sha256,
        tenant_id=resolved_sp.tenant_id,
    )

    if manifest is not None:
        if "enable_thinking" in manifest and manifest["enable_thinking"] not in (None, False):
            raise MongrelKvHttpError(400, "manifest enable_thinking must be false or null", "mongrel_kv_security_error")
        has_ch = isinstance(manifest.get("content_hash"), str) and bool(manifest["content_hash"].strip())
        has_chk = isinstance(manifest.get("checksum"), str) and bool(manifest["checksum"].strip())
        if (has_ch or has_chk) and raw_sidecar_bytes is None:
            raise MongrelKvHttpError(
                400, "manifest content_hash/checksum requires a verified .raw sidecar", "mongrel_kv_security_error"
            )
        if (config.hmac_key is not None or config.require_checksum) and (not has_ch or not has_chk):
            raise MongrelKvHttpError(
                400,
                "authenticated or checksum-required manifest must bind non-empty content_hash and checksum",
                "mongrel_kv_security_error",
            )
        msys = manifest.get("system_prompt_sha256")
        if config.require_system_prompt_sha256 and not msys:
            raise MongrelKvHttpError(400, "manifest missing required system_prompt_sha256", "mongrel_kv_security_error")
        if msys:
            norm_msys = _check_hex64(msys, "manifest system_prompt_sha256", "mongrel_kv_security_error")
            if not hmac.compare_digest(norm_msys, eff_sys_sha):
                raise MongrelKvHttpError(
                    400, "effective system_prompt_sha256 disagrees with manifest", "mongrel_kv_security_error"
                )
        bfp = manifest.get("base_fingerprint")
        has_fp = isinstance(bfp, dict) and bool(bfp.get("vo_basis_sha256"))
        if config.require_base_fingerprint and not has_fp:
            raise MongrelKvHttpError(400, "manifest missing required base_fingerprint", "mongrel_kv_security_error")
        if config.expected_base_fingerprint is not None:
            if not has_fp:
                raise MongrelKvHttpError(400, "manifest missing base_fingerprint", "mongrel_kv_security_error")
            mvo = _check_hex64(bfp["vo_basis_sha256"], "manifest vo_basis_sha256", "mongrel_kv_security_error")
            want_cfg = _check_hex64(config.expected_base_fingerprint, "config expected_base_fingerprint", "mongrel_kv_security_error")
            if not hmac.compare_digest(mvo, want_cfg):
                raise MongrelKvHttpError(
                    400, "server expected_base_fingerprint disagrees with manifest", "mongrel_kv_security_error"
                )
        if config.expected_is_oscar_rv_folded is not None:
            if not isinstance(bfp, dict) or "is_oscar_rv_folded" not in bfp:
                raise MongrelKvHttpError(
                    400, "manifest missing required is_oscar_rv_folded", "mongrel_kv_security_error"
                )
            folded = bfp["is_oscar_rv_folded"]
            if not isinstance(folded, bool):
                raise MongrelKvHttpError(
                    400, "manifest is_oscar_rv_folded must be a strict boolean", "mongrel_kv_security_error"
                )
            if folded is not config.expected_is_oscar_rv_folded:
                raise MongrelKvHttpError(
                    400, "manifest is_oscar_rv_folded disagrees with loaded model", "mongrel_kv_security_error"
                )
        if sp.expected_base_fingerprint is not None:
            if not has_fp:
                raise MongrelKvHttpError(400, "manifest missing base_fingerprint", "mongrel_kv_security_error")
            mvo = _check_hex64(bfp["vo_basis_sha256"], "manifest vo_basis_sha256", "mongrel_kv_security_error")
            if not hmac.compare_digest(mvo, sp.expected_base_fingerprint):
                raise MongrelKvHttpError(
                    400, "request expected_base_fingerprint disagrees with manifest", "mongrel_kv_security_error"
                )

    if isinstance(page, (mk.Qwen4StatePage, mk.CascadeStatePage)):
        # parse_mhsp() already verified SHA256(le32(tok_hist)) == prefix_token_sha256.
        _verify_hybrid_envelope_and_manifest(mk, config, sp, page, manifest, tok_hist_verified=True)

    return (
        mk.LoadedMongrelKVPage(
            page=page, sha256=blob_sha256, crc32=blob_crc32, nbytes=len(raw_blob), manifest=manifest, source_path=None
        ),
        resolved_sp,
    )


def validate_chat_request(
    config: MongrelKvConfig,
    body: dict[str, Any],
    *,
    max_model_len: int,
    target_override: ModelTargetConfig | None = None,
    page_store: MongrelKvPageStore | None = None,
    headers: Any = None,
) -> PreparedMongrelKv | None:
    """Validate & verify opt-in MongrelKV fields on /v1/chat/completions; returns None if omitted."""
    if not has_mongrel_kv_fields(body):
        return None
    if not config.enabled:
        raise MongrelKvHttpError(
            400,
            "MongrelKV page loading is disabled; restart inferd with --enable-mongrel-kv-dir",
            "mongrel_kv_disabled",
            "mongrel_kv_page",
        )

    inferd_block = body.get("inferd")
    if inferd_block is not None and not isinstance(inferd_block, dict):
        raise MongrelKvHttpError(400, "inferd policy block must be an object", "invalid_mongrel_kv_request", "inferd")
    _reject_thinking_and_policy_fields(body, inferd_block)

    for idx, msg in enumerate(body.get("messages") or ()):
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
            for p_idx, part in enumerate(msg["content"]):
                if (
                    not isinstance(part, dict)
                    or part.get("type") != "text"
                    or any(k in part for k in _MEDIA_KEYS)
                ):
                    raise MongrelKvHttpError(
                        400,
                        f"multimodal content at messages[{idx}].content[{p_idx}] cannot be combined with MongrelKV",
                        "invalid_mongrel_kv_request",
                        "messages",
                    )

    specs = parse_page_specs(body, max_pages=config.max_pages_per_request)
    hdr_tenant_raw = _header_ci_strict(headers, "x-tenant-id", field="X-Tenant-Id")
    if hdr_tenant_raw is not None:
        hdr_tenant = _normalize_cache_label(hdr_tenant_raw, "tenant_id", allow_default=False)
        resolved_specs: list[PageSpec] = []
        for sp in specs:
            if sp.tenant_id is not None and sp.tenant_id != hdr_tenant:
                raise MongrelKvHttpError(
                    400,
                    "X-Tenant-Id header disagrees with page tenant_id",
                    "mongrel_kv_security_error",
                    "tenant_id",
                )
            resolved_specs.append(
                sp
                if sp.tenant_id is not None
                else PageSpec(
                    path=sp.path,
                    page_handle=sp.page_handle,
                    manifest_path=sp.manifest_path,
                    raw_path=sp.raw_path,
                    pos_offset=sp.pos_offset,
                    expected_crc32=sp.expected_crc32,
                    expected_sha256=sp.expected_sha256,
                    expected_system_prompt_sha256=sp.expected_system_prompt_sha256,
                    expected_base_fingerprint=sp.expected_base_fingerprint,
                    expected_model_fingerprint=sp.expected_model_fingerprint,
                    expected_tokenizer_fingerprint=sp.expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=sp.expected_adapter_fingerprint,
                    expected_prefix_token_sha256=sp.expected_prefix_token_sha256,
                    tenant_id=hdr_tenant,
                )
            )
        specs = tuple(resolved_specs)
    eff_sys_sha = extract_effective_system_prompt_sha256(body)
    mk = _load_sdk()

    loaded_pairs = [_load_and_verify_single(mk, config, sp, eff_sys_sha, page_store) for sp in specs]
    loaded_pages = [p[0] for p in loaded_pairs]
    specs = tuple(p[1] for p in loaded_pairs)
    first = loaded_pages[0].page
    tgt = target_override if target_override is not None else config.target
    ctx_cap = min(max_model_len or config.max_total_tokens, config.max_total_tokens)

    def _derive_salt(shas: tuple[str, ...], start_pos: int, base_fp: str | None) -> str:
        try:
            return mk.compute_prefix_cache_isolation_salt(
                specs[0].tenant_id or "",
                shas,
                system_prompt_sha256=eff_sys_sha,
                base_fingerprint=base_fp,
                pos_offset=start_pos,
            )
        except mk.MongrelKVError as exc:
            raise _map_sdk_error(mk, exc) from exc

    if isinstance(first, mk.MongrelKVPage):
        if any(not isinstance(x.page, mk.MongrelKVPage) for x in loaded_pages):
            raise MongrelKvHttpError(400, "cannot mix non-MKKV pages in mongrel_kv_pages", "invalid_mongrel_kv_request")
        if tgt.kind != "mkkv":
            raise MongrelKvHttpError(
                400,
                f"MKKV sparse KV pages are unsupported on inferd checkpoint type {tgt.model_type!r}",
                "unsupported_mongrel_kv_architecture",
            )
        if config.kv4_enabled:
            raise MongrelKvHttpError(
                400, "MongrelKV requires BF16 or KV8 paged KV; KV4=1 fails closed", "unsupported_mongrel_kv_runtime"
            )
        start_pos = specs[0].pos_offset if specs[0].pos_offset is not None else 0
        if start_pos != 0 and not config.allow_nonzero_pos_offset:
            raise MongrelKvHttpError(
                400,
                "live serving requires MKKV pos_offset == 0 (no unprefilled prefix gap)",
                "invalid_mongrel_kv_page",
            )
        cursor, total_tokens = start_pos, 0
        total_global = len(tgt.global_layers)
        total_swa = tgt.num_layers - total_global
        common_layer_ids: tuple[int, ...] | None = None

        for idx, (sp, ld) in enumerate(zip(specs, loaded_pages, strict=True)):
            pg = ld.page
            covered_global = 0
            covered_swa = 0
            layer_ids: list[int] = []
            seen_layer_ids: set[int] = set()
            for layer in pg.layers:
                if layer.layer_id in seen_layer_ids:
                    raise MongrelKvHttpError(
                        400, f"MKKV page contains duplicate layer_id {layer.layer_id}", "invalid_mongrel_kv_page"
                    )
                seen_layer_ids.add(layer.layer_id)
                if not (0 <= layer.layer_id < tgt.num_layers):
                    raise MongrelKvHttpError(
                        400,
                        f"MKKV layer_id {layer.layer_id} out of range for {tgt.model_type!r} ({tgt.num_layers} layers)",
                        "unsupported_mongrel_kv_architecture",
                    )
                is_glob = layer.layer_id in tgt.global_layers
                if bool(layer.is_global) != is_glob:
                    raise MongrelKvHttpError(
                        400,
                        f"MKKV layer {layer.layer_id} is_global disagrees with {tgt.model_type!r} schedule",
                        "unsupported_mongrel_kv_architecture",
                    )
                exp_hkv = tgt.global_kv_heads if is_glob else tgt.local_kv_heads
                if pg.n_kv_heads != exp_hkv:
                    raise MongrelKvHttpError(
                        400,
                        f"MKKV n_kv_heads ({pg.n_kv_heads}) does not match {tgt.model_type!r} ({exp_hkv})",
                        "unsupported_mongrel_kv_architecture",
                    )
                exp_hd = tgt.global_head_dim if is_glob else tgt.local_head_dim
                if layer.head_dim != exp_hd:
                    raise MongrelKvHttpError(
                        400,
                        f"MKKV layer {layer.layer_id} head_dim={layer.head_dim} != expected {exp_hd}",
                        "unsupported_mongrel_kv_architecture",
                    )
                if is_glob:
                    covered_global += 1
                else:
                    covered_swa += 1
                layer_ids.append(layer.layer_id)
            if covered_global != total_global:
                raise MongrelKvHttpError(
                    400,
                    f"MKKV page covers {covered_global}/{total_global} global layers (complete global coverage required)",
                    "unsupported_mongrel_kv_architecture",
                )
            if covered_swa not in (0, total_swa) and pg.scope != "fa_plus_22":
                raise MongrelKvHttpError(
                    400,
                    f"MKKV SWA layers must be all or zero covered (got {covered_swa}/{total_swa})",
                    "unsupported_mongrel_kv_architecture",
                )
            if len(specs) > 1 and covered_swa > 0:
                raise MongrelKvHttpError(
                    400,
                    "multi-page MKKV stacking is forbidden when local SWA layers are present",
                    "invalid_mongrel_kv_page",
                )
            sorted_ids = tuple(sorted(layer_ids))
            pos_off = start_pos if idx == 0 else cursor
            if idx == 0:
                common_layer_ids = sorted_ids
            else:
                if sp.pos_offset is not None and sp.pos_offset != cursor:
                    raise MongrelKvHttpError(400, "composed MKKV pos_offset must be contiguous", "invalid_mongrel_kv_page")
                if pg.scope != first.scope or pg.n_kv_heads != first.n_kv_heads or sorted_ids != common_layer_ids:
                    raise MongrelKvHttpError(
                        400,
                        "composed MKKV pages must share scope, n_kv_heads, and exact populated layer set",
                        "invalid_mongrel_kv_page",
                    )
            p_orig = 0
            if ld.manifest and ld.manifest.get("captured_token_origin") is not None:
                raw_orig = ld.manifest["captured_token_origin"]
                if not isinstance(raw_orig, int) or isinstance(raw_orig, bool) or raw_orig < 0:
                    raise MongrelKvHttpError(400, "invalid captured_token_origin", "invalid_mongrel_kv_page")
                p_orig = raw_orig
            if (pos_off - p_orig) != 0 and any(not l.is_global for l in pg.layers):
                raise MongrelKvHttpError(
                    400, "MKKV local SWA layer cannot be RoPE-rebased with non-zero delta_pos", "invalid_mongrel_kv_page"
                )
            cursor += pg.n_tokens
            total_tokens += pg.n_tokens
            if cursor > ctx_cap:
                raise MongrelKvHttpError(400, "MKKV composed end position exceeds context window", "invalid_mongrel_kv_page")
        pop = set(common_layer_ids or ())
        unpop = tuple(lid for lid in range(tgt.num_layers) if lid not in tgt.global_layers and lid not in pop)
        if unpop and not config.allow_sparse_swa:
            raise MongrelKvHttpError(
                400,
                "Metal PagedWindow attention does not yet mask unpopulated SWA prefix slots (full-layer MKKV or CUDA GL required)",
                "unsupported_mongrel_kv_runtime",
            )
        shas = tuple(x.sha256 for x in loaded_pages)
        iso = _derive_salt(
            shas,
            start_pos,
            config.expected_base_fingerprint or specs[0].expected_base_fingerprint or loaded_pages[0].base_fingerprint,
        )
        return PreparedMongrelKv(
            format="MKKV",
            total_tokens=total_tokens,
            start_pos=start_pos,
            isolation_key=iso,
            effective_system_prompt_sha256=eff_sys_sha,
            specs=specs,
            page_sha256s=shas,
            unpopulated_swa_layers=unpop,
            decoded_pages=tuple(x.page for x in loaded_pages),
        )

    if isinstance(first, mk.Qwen4StatePage):
        if len(specs) > 1:
            raise MongrelKvHttpError(400, "MHSP cannot be composed in mongrel_kv_pages", "invalid_mongrel_kv_request")
        if specs[0].pos_offset not in (None, 0):
            raise MongrelKvHttpError(400, "MHSP requires pos_offset == 0", "invalid_mongrel_kv_page")
        mhsp_orig = (loaded_pages[0].manifest or {}).get("captured_token_origin")
        if mhsp_orig not in (None, 0):
            raise MongrelKvHttpError(400, "MHSP requires captured_token_origin == 0", "mongrel_kv_security_error")
        if tgt.kind != "mhsp":
            raise MongrelKvHttpError(
                400,
                f"MHSP Qwen4 pages are unsupported on inferd checkpoint type {tgt.model_type!r}",
                "unsupported_mongrel_kv_architecture",
            )
        if config.kv4_enabled or config.state_bf16:
            raise MongrelKvHttpError(
                400,
                "MHSP requires BF16/KV8 paged KV and FP32 recurrent state (KV4=0, STATE_BF16=0, non-fast STATE)",
                "unsupported_mongrel_kv_runtime",
            )
        h = first.header
        for fname, got, want in (
            ("hidden", h.hidden, tgt.hidden),
            ("n_layers", h.n_layers, tgt.num_layers),
            ("n_qsa", h.n_qsa, tgt.n_qsa),
            ("n_gdn", h.n_gdn, tgt.n_gdn),
            ("n_kv_heads", h.n_kv_heads, tgt.n_kv_heads),
            ("head_dim", h.head_dim, tgt.head_dim),
            ("idx_hd", h.idx_hd, tgt.idx_hd),
            ("idx_kpool", h.idx_kpool, tgt.idx_kpool),
            ("ple_index", h.ple_index, tgt.ple_index),
            ("hc", h.hc, tgt.hc),
            ("gdn_nk", h.gdn_nk, tgt.gdn_nk),
            ("gdn_nv", h.gdn_nv, tgt.gdn_nv),
            ("gdn_dk", h.gdn_dk, tgt.gdn_dk),
            ("gdn_dv", h.gdn_dv, tgt.gdn_dv),
            ("gdn_dconv", h.gdn_dconv, tgt.gdn_dconv),
            ("ple_conv_k", h.ple_conv_k, tgt.ple_conv_k),
            ("ple_ngram", h.ple_ngram, tgt.ple_ngram),
            ("vocab", h.vocab, tgt.vocab),
        ):
            if got != want:
                raise MongrelKvHttpError(
                    400,
                    f"MHSP header.{fname}={got} disagrees with loaded checkpoint ({want})",
                    "unsupported_mongrel_kv_architecture",
                )
        n_pos = first.envelope.n_pos
        if n_pos > ctx_cap:
            raise MongrelKvHttpError(400, "MHSP n_pos exceeds context window", "invalid_mongrel_kv_page")
        vocab = first.header.vocab
        if vocab > 0 and len(first.tok_hist) > 0:
            if int(first.tok_hist.min()) < 0 or int(first.tok_hist.max()) >= vocab:
                raise MongrelKvHttpError(400, "MHSP tok_hist token id out of [0, vocab) bounds", "invalid_mongrel_kv_page")
        seen_mhsp_lids: set[int] = set()
        seen_qsa = 0
        seen_gdn = 0
        seen_mtp = 0
        for l in first.layers:
            if l.row.layer_type == mk.MHSP_LAYER_TYPE_MTP:
                if h.has_mtp == 0:
                    raise MongrelKvHttpError(400, "MHSP MTP layer row present while has_mtp == 0", "invalid_mongrel_kv_page")
                if l.row.presence & mk.MHSP_PRESENCE_INDEXER:
                    raise MongrelKvHttpError(400, "MHSP MTP layer must not carry PRESENCE_INDEXER", "invalid_mongrel_kv_page")
                seen_mtp += 1
                if seen_mtp > 1:
                    raise MongrelKvHttpError(400, "MHSP contains duplicate MTP layer rows", "invalid_mongrel_kv_page")
                continue
            if l.row.layer_id in seen_mhsp_lids:
                raise MongrelKvHttpError(400, f"MHSP contains duplicate layer_id {l.row.layer_id}", "invalid_mongrel_kv_page")
            seen_mhsp_lids.add(l.row.layer_id)
            if l.row.layer_type == mk.MHSP_LAYER_TYPE_QSA:
                if l.row.layer_id not in tgt.qsa_layers:
                    raise MongrelKvHttpError(
                        400,
                        f"MHSP QSA layer_id {l.row.layer_id} disagrees with loaded checkpoint schedule",
                        "unsupported_mongrel_kv_architecture",
                    )
                if (l.row.presence & mk.MHSP_PRESENCE_INDEXER) and (l.row.pool_stride < 1 or l.row.pool_stride > 64):
                    raise MongrelKvHttpError(400, "MHSP QSA indexer pool_stride outside [1, 64]", "invalid_mongrel_kv_page")
                if not (l.row.presence & mk.MHSP_PRESENCE_KV) or (
                    (n_pos > 0 or l.row.n_pool > 0) and not (l.row.presence & mk.MHSP_PRESENCE_INDEXER)
                ):
                    raise MongrelKvHttpError(400, "MHSP QSA missing required KV or indexer state", "invalid_mongrel_kv_page")
                if getattr(first, "tensors_decoded", True) and (
                    l.k_bytes is None
                    or l.v_bytes is None
                    or ((n_pos > 0 or l.row.n_pool > 0) and l.indexer is None)
                ):
                    raise MongrelKvHttpError(400, "MHSP QSA missing required KV or indexer state", "invalid_mongrel_kv_page")
                seen_qsa += 1
            elif l.row.layer_type == mk.MHSP_LAYER_TYPE_GDN:
                if l.row.layer_id in tgt.qsa_layers or not (0 <= l.row.layer_id < tgt.num_layers):
                    raise MongrelKvHttpError(
                        400,
                        f"MHSP GDN layer_id {l.row.layer_id} disagrees with loaded checkpoint schedule",
                        "unsupported_mongrel_kv_architecture",
                    )
                if n_pos > 0 and (
                    not (l.row.presence & mk.MHSP_PRESENCE_CONV) or not (l.row.presence & mk.MHSP_PRESENCE_GDN)
                ):
                    raise MongrelKvHttpError(400, "MHSP GDN missing required conv or recurrent state", "invalid_mongrel_kv_page")
                if getattr(first, "tensors_decoded", True) and n_pos > 0 and (
                    l.gdn is None or l.gdn.conv_state is None or (l.gdn.state is None and l.gdn.raw_state_bytes is None)
                ):
                    raise MongrelKvHttpError(400, "MHSP GDN missing required conv or recurrent state", "invalid_mongrel_kv_page")
                seen_gdn += 1
            else:
                raise MongrelKvHttpError(400, f"unsupported MHSP layer_type {l.row.layer_type}", "invalid_mongrel_kv_page")
        if seen_qsa != tgt.n_qsa or seen_gdn != tgt.n_gdn:
            raise MongrelKvHttpError(
                400,
                f"MHSP layer counts (qsa={seen_qsa}, gdn={seen_gdn}) disagree with checkpoint (qsa={tgt.n_qsa}, gdn={tgt.n_gdn})",
                "unsupported_mongrel_kv_architecture",
            )
        shas = (loaded_pages[0].sha256,)
        iso = _derive_salt(
            shas,
            0,
            config.expected_base_fingerprint or specs[0].expected_base_fingerprint or loaded_pages[0].base_fingerprint,
        )
        return PreparedMongrelKv(
            format="MHSP",
            total_tokens=n_pos,
            start_pos=0,
            isolation_key=iso,
            effective_system_prompt_sha256=eff_sys_sha,
            specs=specs,
            page_sha256s=shas,
            decoded_pages=(first,),
        )

    if isinstance(first, mk.CascadeStatePage):
        if len(specs) > 1:
            raise MongrelKvHttpError(400, "CHSP cannot be composed in mongrel_kv_pages", "invalid_mongrel_kv_request")
        if specs[0].pos_offset not in (None, 0):
            raise MongrelKvHttpError(400, "CHSP requires pos_offset == 0", "invalid_mongrel_kv_page")
        chsp_orig = (loaded_pages[0].manifest or {}).get("captured_token_origin")
        if chsp_orig not in (None, 0):
            raise MongrelKvHttpError(400, "CHSP requires captured_token_origin == 0", "mongrel_kv_security_error")
        if tgt.kind != "chsp":
            raise MongrelKvHttpError(
                400,
                f"CHSP Cascade 3 pages are unsupported on inferd checkpoint type {tgt.model_type!r}",
                "unsupported_mongrel_kv_architecture",
            )
        if config.kv4_enabled:
            raise MongrelKvHttpError(400, "CHSP fails closed under KV4=1", "unsupported_mongrel_kv_runtime")
        if getattr(first, "tensors_decoded", True) and (
            len(first.mamba_layers) != first.header.n_mamba or len(first.attn_layers) != first.header.n_attn
        ):
            raise MongrelKvHttpError(400, "CHSP layer counts disagree with header", "invalid_mongrel_kv_page")
        n_pos = first.envelope.n_pos
        if n_pos > ctx_cap:
            raise MongrelKvHttpError(400, "CHSP n_pos exceeds context window", "invalid_mongrel_kv_page")
        shas = (loaded_pages[0].sha256,)
        iso = _derive_salt(
            shas,
            0,
            config.expected_base_fingerprint or specs[0].expected_base_fingerprint or loaded_pages[0].base_fingerprint,
        )
        return PreparedMongrelKv(
            format="CHSP",
            total_tokens=n_pos,
            start_pos=0,
            isolation_key=iso,
            effective_system_prompt_sha256=eff_sys_sha,
            specs=specs,
            page_sha256s=shas,
            decoded_pages=(first,),
        )

    raise MongrelKvHttpError(400, "unrecognized MongrelKV page type", "invalid_mongrel_kv_page")


# ---------------------------------------------------------------------------
# Bounded Tenant-Scoped Page Store + /props & /v1/mongrelkv/pages HTTP Helpers
# ---------------------------------------------------------------------------

_DEFAULT_PAGE_STORE_MAX_ENTRIES = 64
_DEFAULT_PAGE_STORE_MAX_BYTES = 512 * 1024 * 1024
_MAX_CACHE_LABEL_LEN = 128


def _normalize_cache_label(raw: Any, field: str, *, allow_default: bool = False) -> str:
    if raw is None:
        if allow_default:
            return ""
        raise MongrelKvHttpError(400, f"{field} must be a non-empty string", "invalid_mongrel_kv_request", field)
    if not isinstance(raw, str):
        raise MongrelKvHttpError(400, f"{field} must be a string", "invalid_mongrel_kv_request", field)
    s = raw.strip()
    if not s:
        if allow_default:
            return ""
        raise MongrelKvHttpError(400, f"{field} must not be empty", "invalid_mongrel_kv_request", field)
    if (
        len(s) > _MAX_CACHE_LABEL_LEN
        or "\x00" in s
        or "/" in s
        or "\\" in s
        or s in (".", "..")
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in s)
    ):
        raise MongrelKvHttpError(
            400, f"{field} contains forbidden characters or exceeds {_MAX_CACHE_LABEL_LEN} chars", "invalid_mongrel_kv_request", field
        )
    return s


@dataclass(frozen=True)
class CachedPageEntry:
    blob: bytes
    sha256: str
    fmt: str
    n_tokens: int
    n_layers: int
    materialized_path: Path | None = None
    materialized_relpath: str | None = None
    handle: str = ""
    parsed_page: Any = None
    strict_bolt_geometry: bool = False
    crc32: int | None = None
    expanded_bytes: int = 0

    @property
    def memory_bytes(self) -> int:
        return len(self.blob) + max(0, int(self.expanded_bytes))


class MongrelKvPageStore:
    """Thread-safe, bounded, tenant-scoped page cache for `/v1/mongrelkv/pages`."""

    def __init__(
        self,
        *,
        max_entries: int = _DEFAULT_PAGE_STORE_MAX_ENTRIES,
        max_total_bytes: int = _DEFAULT_PAGE_STORE_MAX_BYTES,
        materialize_root: Path | None = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_total_bytes = max(1, int(max_total_bytes))
        self._materialize_root = materialize_root
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], CachedPageEntry] = {}
        self._explicit_keys: set[tuple[str, str]] = set()
        self._order: list[tuple[str, str]] = []
        self._total_bytes = 0
        atexit.register(self.clear)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def _unlink_entry(self, entry: CachedPageEntry) -> None:
        if entry.materialized_path is not None:
            try:
                entry.materialized_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _try_materialize(self, tenant: str, handle: str, fmt: str, sha: str, blob: bytes) -> tuple[Path | None, str | None]:
        if self._materialize_root is None:
            return None, None
        tmp_path: Path | None = None
        try:
            cache_dir = self._materialize_root.resolve(strict=True) / ".mongrelkv_cache"
            cache_dir.mkdir(mode=0o700, exist_ok=True)
            key_hash = hashlib.sha256(f"{tenant}\0{handle}\0{sha}".encode("utf-8")).hexdigest()[:32]
            fname = f"{key_hash}.{fmt}"
            full_path = cache_dir / fname
            tmp_path = cache_dir / f".{fname}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(str(tmp_path), flags, 0o600)
            try:
                view = memoryview(blob)
                written = 0
                while written < len(blob):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write")
                    written += n
            finally:
                os.close(fd)
            os.replace(str(tmp_path), str(full_path))
            tmp_path = None
            return full_path, f".mongrelkv_cache/{fname}"
        except OSError as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise MongrelKvHttpError(
                500, f"failed to materialize cached MongrelKV page: {exc}", "mongrel_kv_io_error"
            ) from exc

    def put(
        self,
        tenant_id: str | None,
        handle: str | None,
        blob: bytes,
        *,
        fmt: str,
        n_tokens: int,
        n_layers: int,
        auto_handle: bool = False,
        parsed_page: Any = None,
        strict_bolt_geometry: bool = False,
    ) -> CachedPageEntry:
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        nbytes = len(blob)
        expanded = 0
        if parsed_page is not None:
            try:
                expanded = _estimate_page_expanded_bytes(_load_sdk(), parsed_page)
            except Exception:
                expanded = 0
        entry_mem = nbytes + expanded
        if nbytes == 0 or entry_mem > self._max_total_bytes:
            raise MongrelKvHttpError(
                400, f"page size {entry_mem} outside cache budget [1, {self._max_total_bytes}]", "invalid_mongrel_kv_page"
            )
        sha = hashlib.sha256(blob).hexdigest()
        crc = zlib.crc32(blob) & 0xFFFFFFFF
        is_auto = auto_handle or handle is None
        clean_handle = "" if is_auto else _normalize_cache_label(handle, "page_handle", allow_default=False)
        to_unlink: list[CachedPageEntry] = []
        with self._lock:
            if is_auto:
                base = f"mk_{sha[:24]}"
                suffix = 0
                while True:
                    if suffix == 0:
                        cand = base
                    else:
                        suf = f"_{suffix}"
                        cand = f"{base[: _MAX_CACHE_LABEL_LEN - len(suf)]}{suf}"
                    key = (tenant, cand)
                    existing = self._entries.get(key)
                    if existing is None:
                        clean_handle = cand
                        break
                    if key not in self._explicit_keys and existing.sha256 == sha:
                        self._order = [k for k in self._order if k != key]
                        self._order.append(key)
                        if (existing.parsed_page is None and parsed_page is not None) or (
                            strict_bolt_geometry and not existing.strict_bolt_geometry
                        ):
                            new_parsed = parsed_page if parsed_page is not None else existing.parsed_page
                            new_expanded = expanded if parsed_page is not None else existing.expanded_bytes
                            delta_bytes = (len(existing.blob) + new_expanded) - existing.memory_bytes
                            while self._order and self._total_bytes + delta_bytes > self._max_total_bytes:
                                oldest = self._order[0]
                                if oldest == key:
                                    break
                                self._order.pop(0)
                                rem = self._entries.pop(oldest, None)
                                self._explicit_keys.discard(oldest)
                                if rem is not None:
                                    self._total_bytes -= rem.memory_bytes
                                    to_unlink.append(rem)
                            existing = CachedPageEntry(
                                blob=existing.blob,
                                sha256=existing.sha256,
                                fmt=existing.fmt,
                                n_tokens=existing.n_tokens,
                                n_layers=existing.n_layers,
                                materialized_path=existing.materialized_path,
                                materialized_relpath=existing.materialized_relpath,
                                handle=existing.handle,
                                parsed_page=new_parsed,
                                strict_bolt_geometry=existing.strict_bolt_geometry or strict_bolt_geometry,
                                crc32=existing.crc32,
                                expanded_bytes=new_expanded,
                            )
                            self._entries[key] = existing
                            self._total_bytes += delta_bytes
                        for old in to_unlink:
                            self._unlink_entry(old)
                        return existing
                    suffix += 1
            else:
                key = (tenant, clean_handle)

            prev_existing = self._entries.get(key)
            reuse_mat = False
            if (
                prev_existing is not None
                and prev_existing.sha256 == sha
                and prev_existing.fmt == fmt
                and prev_existing.materialized_path is not None
            ):
                try:
                    st_prev = os.lstat(prev_existing.materialized_path)
                    reuse_mat = stat.S_ISREG(st_prev.st_mode) and st_prev.st_size == nbytes
                except OSError:
                    reuse_mat = False
            if reuse_mat:
                assert prev_existing is not None
                mat_path, mat_rel = prev_existing.materialized_path, prev_existing.materialized_relpath
                prev_crc = prev_existing.crc32 if prev_existing.crc32 is not None else crc
            else:
                mat_path, mat_rel = self._try_materialize(tenant, clean_handle, fmt, sha, blob)
                prev_crc = crc
            entry = CachedPageEntry(
                blob=blob,
                sha256=sha,
                fmt=fmt,
                n_tokens=n_tokens,
                n_layers=n_layers,
                materialized_path=mat_path,
                materialized_relpath=mat_rel,
                handle=clean_handle,
                parsed_page=parsed_page,
                strict_bolt_geometry=strict_bolt_geometry,
                crc32=prev_crc,
                expanded_bytes=expanded,
            )
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev.memory_bytes
                self._order = [k for k in self._order if k != key]
                if prev.materialized_path != entry.materialized_path:
                    to_unlink.append(prev)
            while self._order and (
                len(self._entries) >= self._max_entries or self._total_bytes + entry.memory_bytes > self._max_total_bytes
            ):
                oldest = self._order.pop(0)
                removed = self._entries.pop(oldest, None)
                self._explicit_keys.discard(oldest)
                if removed is not None:
                    self._total_bytes -= removed.memory_bytes
                    to_unlink.append(removed)
            self._entries[key] = entry
            if is_auto:
                self._explicit_keys.discard(key)
            else:
                self._explicit_keys.add(key)
            self._order.append(key)
            self._total_bytes += entry.memory_bytes
        for old in to_unlink:
            self._unlink_entry(old)
        return entry

    def get(self, tenant_id: str | None, handle: str) -> CachedPageEntry:
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        key = (tenant, clean_handle)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._order = [k for k in self._order if k != key]
                self._order.append(key)
        if entry is None:
            raise MongrelKvHttpError(
                400, f"MongrelKV page_handle {clean_handle!r} not found in tenant scope", "invalid_mongrel_kv_request", "page_handle"
            )
        return entry

    def get_crc32(self, tenant_id: str | None, handle: str, entry: CachedPageEntry) -> int:
        if entry.crc32 is not None:
            return entry.crc32
        crc = zlib.crc32(entry.blob) & 0xFFFFFFFF
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        key = (tenant, clean_handle)
        with self._lock:
            cur = self._entries.get(key)
            if cur is not None and cur.sha256 == entry.sha256 and cur.crc32 is None:
                self._entries[key] = CachedPageEntry(
                    blob=cur.blob,
                    sha256=cur.sha256,
                    fmt=cur.fmt,
                    n_tokens=cur.n_tokens,
                    n_layers=cur.n_layers,
                    materialized_path=cur.materialized_path,
                    materialized_relpath=cur.materialized_relpath,
                    handle=cur.handle,
                    parsed_page=cur.parsed_page,
                    strict_bolt_geometry=cur.strict_bolt_geometry,
                    crc32=crc,
                    expanded_bytes=cur.expanded_bytes,
                )
        return crc

    def delete(self, tenant_id: str | None, handle: str) -> bool:
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        key = (tenant, clean_handle)
        with self._lock:
            removed = self._entries.pop(key, None)
            self._explicit_keys.discard(key)
            if removed is None:
                return False
            self._total_bytes -= removed.memory_bytes
            self._order = [k for k in self._order if k != key]
        self._unlink_entry(removed)
        return True

    def clear(self) -> None:
        with self._lock:
            removed = list(self._entries.values())
            self._entries.clear()
            self._explicit_keys.clear()
            self._order.clear()
            self._total_bytes = 0
        for item in removed:
            self._unlink_entry(item)


def props_payload(
    config: MongrelKvConfig,
    page_store: MongrelKvPageStore | None = None,
    *,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Build `/props` capability advertisement matching canonical MongrelKV contract."""
    tgt = config.target
    fmt = tgt.kind if tgt.kind in ("mkkv", "mhsp", "chsp") else "none"
    active = config.enabled and fmt != "none" and not config.kv4_enabled and not (fmt == "mhsp" and config.state_bf16)
    out: dict[str, Any] = {
        "supports_mongrel_kv": active,
        "supports_mongrel_kv_v2": active,
        "supports_mongrel_kv_hybrid": active and fmt in ("mhsp", "chsp"),
        "supports_mongrel_kv_page_cache": active and page_store is not None,
        "supports_mongrel_kv_binary_put": active and page_store is not None,
        "supports_mongrel_kv_kv_min_pos": active and fmt == "mkkv" and config.allow_sparse_swa,
        "mongrel_kv_format": fmt if active else "none",
        "model_type": tgt.model_type,
        "cached_pages": len(page_store) if page_store is not None else 0,
    }
    if model_id is not None:
        out["model_id"] = model_id
    return out


def _header_ci_strict(headers: Any, *names: str, field: str) -> str | None:
    if not headers:
        return None
    if hasattr(headers, "multi_items"):
        pairs = headers.multi_items()
    elif hasattr(headers, "items"):
        pairs = headers.items()
    else:
        pairs = headers
    want = {n.lower() for n in names}
    vals = [str(v) for k, v in pairs if str(k).lower() in want and v is not None]
    if not vals:
        return None
    stripped = [v.strip() for v in vals]
    if any(not v for v in stripped):
        raise MongrelKvHttpError(400, f"{field} header must not be empty", "invalid_mongrel_kv_request", field)
    if len(set(stripped)) > 1:
        raise MongrelKvHttpError(400, f"conflicting duplicate {field} headers", "invalid_mongrel_kv_request", field)
    return stripped[0]


def put_page_request(
    config: MongrelKvConfig,
    page_store: MongrelKvPageStore | None,
    raw_body: bytes,
    *,
    content_type: str,
    headers: Any,
    target_override: ModelTargetConfig | None = None,
) -> dict[str, Any]:
    """Validate and cache a page for `POST /v1/mongrelkv/pages` (binary octet-stream or JSON)."""
    if not config.enabled or page_store is None:
        raise MongrelKvHttpError(
            400, "MongrelKV page loading is disabled; restart inferd with --enable-mongrel-kv-dir", "mongrel_kv_disabled"
        )
    mk = _load_sdk()
    max_blob = _resolve_sdk_max_blob_bytes(mk)
    hdr_tenant_raw = _header_ci_strict(headers, "x-tenant-id", field="X-Tenant-Id")
    hdr_handle_raw = _header_ci_strict(headers, "x-mongrelkv-handle", "x-mongrelkv-page-id", field="X-MongrelKV-Handle")
    hdr_tenant = _normalize_cache_label(hdr_tenant_raw, "tenant_id", allow_default=False) if hdr_tenant_raw is not None else None
    hdr_handle = _normalize_cache_label(hdr_handle_raw, "page_handle", allow_default=False) if hdr_handle_raw is not None else None
    ct = (content_type or "").split(";", 1)[0].strip().lower()

    if ct == "application/octet-stream":
        if not raw_body or len(raw_body) > max_blob:
            raise MongrelKvHttpError(400, f"binary page size {len(raw_body)} outside [1, {max_blob}]", "invalid_mongrel_kv_page")
        blob = raw_body
        tenant = hdr_tenant if hdr_tenant is not None else ""
        req_handle = hdr_handle
    else:
        try:
            obj = mk.parse_strict_json_object(raw_body, "/v1/mongrelkv/pages body")
        except mk.MongrelKVError as exc:
            raise _map_sdk_error(mk, exc) from exc
        allowed = {"page_handle", "tenant_id", "mongrel_kv_v2_b64", "mongrelkv_v2_b64", "page_b64"}
        unk = sorted(set(obj.keys()) - allowed)
        if unk:
            raise MongrelKvHttpError(400, f"unknown key {unk[0]!r} in /v1/mongrelkv/pages body", "invalid_mongrel_kv_request")
        b64_keys = [k for k in ("mongrel_kv_v2_b64", "mongrelkv_v2_b64", "page_b64") if obj.get(k) is not None]
        if len(b64_keys) != 1:
            raise MongrelKvHttpError(
                400, "expected exactly one of mongrel_kv_v2_b64, mongrelkv_v2_b64, or page_b64", "invalid_mongrel_kv_request"
            )
        b64_raw = obj[b64_keys[0]]
        if not isinstance(b64_raw, str) or not b64_raw.strip():
            raise MongrelKvHttpError(400, f"{b64_keys[0]} must be a non-empty base64 string", "invalid_mongrel_kv_request")
        s_b64 = b64_raw.strip()
        if len(s_b64) > ((max_blob + 2) // 3) * 4 + 16:
            raise MongrelKvHttpError(400, f"{b64_keys[0]} exceeds {max_blob}-byte ceiling", "invalid_mongrel_kv_page")
        try:
            blob = base64.b64decode(s_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise MongrelKvHttpError(400, f"invalid base64 in {b64_keys[0]}: {exc}", "invalid_mongrel_kv_request") from exc
        if not blob or len(blob) > max_blob:
            raise MongrelKvHttpError(400, f"decoded page size {len(blob)} outside [1, {max_blob}]", "invalid_mongrel_kv_page")
        body_tenant = (
            _normalize_cache_label(obj["tenant_id"], "tenant_id", allow_default=False)
            if obj.get("tenant_id") is not None
            else None
        )
        if body_tenant is not None and hdr_tenant is not None and body_tenant != hdr_tenant:
            raise MongrelKvHttpError(
                400, "X-Tenant-Id header disagrees with body tenant_id", "mongrel_kv_security_error", "tenant_id"
            )
        tenant = body_tenant if body_tenant is not None else (hdr_tenant if hdr_tenant is not None else "")

        body_handle = (
            _normalize_cache_label(obj["page_handle"], "page_handle", allow_default=False)
            if obj.get("page_handle") is not None
            else None
        )
        if body_handle is not None and hdr_handle is not None and body_handle != hdr_handle:
            raise MongrelKvHttpError(
                400, "X-MongrelKV-Handle header disagrees with body page_handle", "invalid_mongrel_kv_request", "page_handle"
            )
        req_handle = body_handle if body_handle is not None else hdr_handle

    try:
        page = _parse_mongrelkv_page_fast(blob, mk, strict_bolt_geometry=config.strict_bolt_geometry)
    except mk.MongrelKVError as exc:
        raise _map_sdk_error(mk, exc) from exc

    tgt = target_override if target_override is not None else config.target
    if isinstance(page, mk.MongrelKVPage):
        if tgt.kind != "mkkv":
            raise MongrelKvHttpError(400, f"MKKV pages are unsupported on {tgt.model_type!r}", "unsupported_mongrel_kv_architecture")
        fmt, n_tokens, n_layers = "mkkv", int(page.n_tokens), len(page.layers)
    elif isinstance(page, mk.Qwen4StatePage):
        if tgt.kind != "mhsp":
            raise MongrelKvHttpError(400, f"MHSP pages are unsupported on {tgt.model_type!r}", "unsupported_mongrel_kv_architecture")
        fmt, n_tokens, n_layers = "mhsp", int(page.envelope.n_pos), len(page.layers)
    elif isinstance(page, mk.CascadeStatePage):
        if tgt.kind != "chsp":
            raise MongrelKvHttpError(400, f"CHSP pages are unsupported on {tgt.model_type!r}", "unsupported_mongrel_kv_architecture")
        fmt, n_tokens, n_layers = "chsp", int(page.envelope.n_pos), int(page.header.n_mamba) + int(page.header.n_attn)
    else:
        raise MongrelKvHttpError(400, "unrecognized MongrelKV page type", "invalid_mongrel_kv_page")

    entry = page_store.put(
        tenant,
        req_handle,
        blob,
        fmt=fmt,
        n_tokens=n_tokens,
        n_layers=n_layers,
        auto_handle=(req_handle is None),
        parsed_page=page,
        strict_bolt_geometry=config.strict_bolt_geometry,
    )
    return {
        "stored": True,
        "page_handle": entry.handle,
        "sha256": entry.sha256,
        "format": entry.fmt,
        "n_tokens": entry.n_tokens,
        "n_layers": entry.n_layers,
        "bytes": len(entry.blob),
    }


def delete_page_request(
    config: MongrelKvConfig,
    page_store: MongrelKvPageStore | None,
    handle: str,
    *,
    headers: Any,
) -> tuple[int, dict[str, Any]]:
    """Evict a tenant-scoped cached page for `DELETE /v1/mongrelkv/pages/{handle}`."""
    if not config.enabled or page_store is None:
        raise MongrelKvHttpError(
            400, "MongrelKV page loading is disabled; restart inferd with --enable-mongrel-kv-dir", "mongrel_kv_disabled"
        )
    hdr_tenant = _header_ci_strict(headers, "x-tenant-id", field="X-Tenant-Id")
    tenant = _normalize_cache_label(hdr_tenant, "tenant_id", allow_default=True)
    deleted = page_store.delete(tenant, handle)
    if not deleted:
        return 404, {
            "error": {
                "message": f"MongrelKV page_handle {handle!r} not found",
                "type": "not_found_error",
                "code": "mongrel_kv_page_not_found",
            }
        }
    return 200, {"deleted": True, "page_handle": handle}
