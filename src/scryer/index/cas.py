"""cas.py - Partition-ready 3-tier Content-Addressable Storage with optional AES-256-GCM encryption.

Defaults:
- ``obfuscate_filenames=True`` and ``shard_depth=2`` for clean filesystem partitioning
  (``<tier>/<aa>/<bb>/<digest>.dat``).
- ``encrypt_at_rest=False`` so apps can opt in to data-at-rest encryption with any
  ``KeyProviderProtocol`` (e.g. ``DPAPIKeyProvider``, ``EnvKeyProvider``,
  ``PassphraseKeyProvider``).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import sys
from pathlib import Path
from typing import Optional

from scryer.index.contracts import CASConfig
from scryer.protocols import ContentStoreProtocol, KeyProviderProtocol


class EnvKeyProvider(KeyProviderProtocol):
    """Supplies a 32-byte AES-256 master key from an environment variable (base64 or hex)."""

    def __init__(self, env_var: str = "SCRYER_CAS_KEY") -> None:
        self.env_var = env_var

    def get_master_key(self) -> bytes:
        raw = os.environ.get(self.env_var, "").strip()
        if not raw:
            raise ValueError(f"Environment variable '{self.env_var}' is not set for CAS encryption.")
        if len(raw) == 64:
            try:
                key = bytes.fromhex(raw)
                if len(key) == 32:
                    return key
            except ValueError:
                pass
        decoded = base64.b64decode(raw)
        if len(decoded) != 32:
            raise ValueError(f"'{self.env_var}' must decode to exactly 32 bytes (got {len(decoded)}).")
        return decoded


class PassphraseKeyProvider(KeyProviderProtocol):
    """Derives a 32-byte AES-256 key from a passphrase using Scrypt and a persisted salt."""

    def __init__(self, passphrase: str, salt_path: str | Path) -> None:
        self.passphrase = passphrase
        self.salt_path = Path(salt_path)
        self._key: Optional[bytes] = None

    def get_master_key(self) -> bytes:
        if self._key is not None:
            return self._key
        from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

        if self.salt_path.exists():
            salt = self.salt_path.read_bytes()
        else:
            self.salt_path.parent.mkdir(parents=True, exist_ok=True)
            salt = os.urandom(16)
            self.salt_path.write_bytes(salt)
        kdf = Scrypt(salt=salt, length=32, n=2**14, r=8, p=1)
        self._key = kdf.derive(self.passphrase.encode("utf-8"))
        return self._key


class DPAPIKeyProvider(KeyProviderProtocol):
    """Windows DPAPI-wrapped 256-bit DEK provider (with non-Windows dev fallback)."""

    def __init__(self, key_path: str | Path, description: str = "Scryer CAS Master Key") -> None:
        self.key_path = Path(key_path)
        self.description = description
        self._master_key: Optional[bytes] = None

    def get_master_key(self) -> bytes:
        if self._master_key is not None:
            return self._master_key
        if self.key_path.exists():
            wrapped = self.key_path.read_bytes()
            self._master_key = self._unwrap(wrapped)
        else:
            self._master_key = os.urandom(32)
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            self.key_path.write_bytes(self._wrap(self._master_key))
        return self._master_key

    def _wrap(self, raw_key: bytes) -> bytes:
        if sys.platform == "win32":
            try:
                import win32crypt

                return win32crypt.CryptProtectData(raw_key, self.description, None, None, None, 0x1)
            except Exception:
                pass
        return b"DEV_DPAPI_WRAPPED:" + raw_key

    def _unwrap(self, wrapped_key: bytes) -> bytes:
        if sys.platform == "win32":
            try:
                import win32crypt

                _, raw = win32crypt.CryptUnprotectData(wrapped_key, None, None, None, 0x1)
                return raw
            except Exception:
                pass
        if wrapped_key.startswith(b"DEV_DPAPI_WRAPPED:"):
            return wrapped_key[len(b"DEV_DPAPI_WRAPPED:") :]
        raise ValueError("Failed to unwrap DPAPI master key.")


class ShardedCAS(ContentStoreProtocol):
    """Sharded 3-tier Content-Addressable Store with optional AES-256-GCM encryption."""

    _ENC_MAGIC = b"SCRYENC1"

    def __init__(
        self,
        config: CASConfig,
        key_provider: Optional[KeyProviderProtocol] = None,
    ) -> None:
        self.config = config
        self.root_dir = Path(config.root_dir)
        self.key_provider = key_provider
        if self.config.encrypt_at_rest and self.key_provider is None:
            raise ValueError("CAS encrypt_at_rest=True requires a key_provider.")
        for tier in self.config.tiers:
            (self.root_dir / tier).mkdir(parents=True, exist_ok=True)

    def _compute_digest(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _obfuscate_ref(self, ref: str) -> str:
        if not self.config.obfuscate_filenames:
            return ref
        secret = self.config.hmac_key
        if secret is None and self.key_provider is not None and self.config.encrypt_at_rest:
            secret = self.key_provider.get_master_key()
        if secret:
            return hmac.new(secret, ref.encode("utf-8"), hashlib.sha256).hexdigest()
        return hashlib.sha256(f"scryer:{ref}".encode("utf-8")).hexdigest()

    def resolve_path(self, tier: str, ref: str) -> Path:
        """Compute the sharded on-disk path for a tier and content reference."""
        file_token = self._obfuscate_ref(ref)
        parts = [self.root_dir, tier]
        depth = max(0, min(4, self.config.shard_depth))
        for idx in range(depth):
            start = idx * 2
            seg = file_token[start : start + 2]
            if len(seg) == 2:
                parts.append(seg)
        parts.append(f"{file_token}.dat")
        return Path(*parts)

    def _encrypt(self, plaintext: bytes) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        assert self.key_provider is not None
        key = self.key_provider.get_master_key()
        nonce = os.urandom(12)
        ciphertext = AESGCM(key).encrypt(nonce, plaintext, None)
        return self._ENC_MAGIC + nonce + ciphertext

    def _decrypt(self, payload: bytes) -> bytes:
        if not payload.startswith(self._ENC_MAGIC):
            return payload
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        assert self.key_provider is not None
        key = self.key_provider.get_master_key()
        nonce_start = len(self._ENC_MAGIC)
        nonce = payload[nonce_start : nonce_start + 12]
        ciphertext = payload[nonce_start + 12 :]
        return AESGCM(key).decrypt(nonce, ciphertext, None)

    def put_bytes(self, tier: str, data: bytes, *, digest: Optional[str] = None) -> str:
        ref = digest or self._compute_digest(data)
        target = self.resolve_path(tier, ref)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = self._encrypt(data) if self.config.encrypt_at_rest else data
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, target)
        return ref

    def get_bytes(self, tier: str, ref: str) -> bytes:
        target = self.resolve_path(tier, ref)
        if not target.exists():
            raise FileNotFoundError(f"CAS object not found: tier='{tier}', ref='{ref}'")
        payload = target.read_bytes()
        if payload.startswith(self._ENC_MAGIC):
            if self.key_provider is None:
                raise ValueError("Encountered encrypted CAS object but no key_provider was configured.")
            return self._decrypt(payload)
        return payload

    def exists(self, tier: str, ref: str) -> bool:
        return self.resolve_path(tier, ref).exists()

    def delete(self, tier: str, ref: str) -> bool:
        target = self.resolve_path(tier, ref)
        if target.exists():
            target.unlink()
            return True
        return False
