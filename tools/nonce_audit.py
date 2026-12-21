"""Recover and audit ECDSA-family nonces from known-key signatures.

The ECDSA signing equation is ``s = k^-1 (e + r x) mod n``; given the
signature ``(r, s)``, the digest ``e``, the private key ``x`` and the group
order ``n`` it solves for the nonce ``k``. Recovery is also provided for the
TPM variants ECSchnorr, SM2 and ECDAA.

This is an audit helper: it only works when the private key is known (test
keys, a provisioned device, an emulator). It also audits batches of
signatures for nonce reuse, repeats, zero nonces and aggregate bias -- the
failure modes that leak a key.

CLI::

    python tools/nonce_audit.py recover --curve nist_p256 --key 0x.. \
        --r 0x.. --s 0x.. --e 0x..
    python tools/nonce_audit.py audit signatures.jsonl

``audit`` reads one JSON object per line: ``r``, ``s`` and ``e`` are
required; ``algorithm`` (default ``ecdsa``), ``curve`` (default
``nist_p256``) and ``key`` (private key, enables nonce checks) are optional.
Exit status is 1 when findings are reported, 2 when there are none but some
record could not be checked (or the file holds no record), else 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Group order n of the curves TPM 2.0 / common ECDSA stacks use. Pass an int
# as `curve` for anything not listed (e.g. the TPM BN curves).
_CURVE_ORDERS = {
    "nist_p192": 0xFFFFFFFFFFFFFFFFFFFFFFFF99DEF836146BC9B1B4D22831,
    "nist_p224": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFF16A2E0B8F03E13DD29455C5C2A3D,
    "nist_p256": 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
    "nist_p384": (
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
    ),
    "nist_p521": (
        0x01FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFA51868783BF2F966B7FCC0148F709A5D03BB5C9B8899C47AEBB6FB71E91386409
    ),
    "sm2_p256": 0xFFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFF7203DF6B21C6052B53BBF40939D54123,
    "secp256k1": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141,
}

_ALGORITHMS = ("ecdsa", "ecschnorr", "sm2", "ecdaa")

# Finding.kind of a record the audit could not (fully) check.
_INVALID = "record_invalid"

_EXIT_CLEAN = 0
_EXIT_FINDINGS = 1
_EXIT_UNCHECKED = 2


class NonceError(ValueError):
    """Malformed or unrecoverable signature input."""


@dataclass(frozen=True)
class SignatureRecord:
    """One signature to audit.

    ``r``, ``s`` and ``e`` are ints, hex strings or bytes. ``key`` is the
    private key when known; without it only nonce-independent checks run.
    """

    r: int | str | bytes
    s: int | str | bytes
    e: int | str | bytes
    algorithm: str = "ecdsa"
    curve: int | str = "nist_p256"
    key: int | str | bytes | None = None


@dataclass(frozen=True)
class Finding:
    """A suspicious property found by :func:`audit`."""

    kind: str
    detail: str


def _to_int(value: int | str | bytes, name: str) -> int:
    """Parse a non-negative integer from int, hex string or big-endian bytes."""
    if isinstance(value, bool):
        raise NonceError(f"{name}: bool is not a scalar")
    if isinstance(value, int):
        if value < 0:
            raise NonceError(f"{name}: negative scalar {value}")
        return value
    if isinstance(value, bytes):
        return int.from_bytes(value, "big")
    if isinstance(value, str):
        text = value.strip().lower()
        if text.startswith("0x"):
            text = text[2:]
        if not text:
            raise NonceError(f"{name}: empty hex string")
        if len(text) % 2:
            text = "0" + text  # odd-length hex is a left-zero-padded digest
        try:
            return int(text, 16)
        except ValueError:
            raise NonceError(f"{name}: {value!r} is not hex") from None
    raise NonceError(f"{name}: unsupported type {type(value).__name__}")


def _to_bytes(value: int | str | bytes) -> bytes:
    """Canonical bytes for ECDAA hashing.

    Hex strings keep their exact bytes (including leading zeros); ints are
    minimal big-endian, so a digest that starts with a zero byte must be
    passed as hex or bytes to be hashed at its original length.
    """
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text.startswith("0x"):
            text = text[2:]
        if len(text) % 2:
            text = "0" + text
        try:
            return bytes.fromhex(text)
        except ValueError:
            raise NonceError(f"e: {value!r} is not hex") from None
    number = _to_int(value, "e")
    return number.to_bytes(max(1, (number.bit_length() + 7) // 8), "big")


def _ecdsa_digest(value: int | str | bytes, n: int) -> int:
    """Leftmost bits of the digest as an int (RFC 6979 bits2int).

    A digest longer than n is cut on the right, not reduced: SHA-256 on P-192
    keeps the top 192 of 256 bits.
    """
    size = n.bit_length()
    if not isinstance(value, int):
        data = _to_bytes(value)
        return int.from_bytes(data, "big") >> max(0, len(data) * 8 - size)

    digest = _to_int(value, "e")
    if digest.bit_length() > size:
        raise NonceError("e: int digest longer than n has no known length; pass hex or bytes")
    return digest


def _algorithm(name: str) -> str:
    """Canonical algorithm name; NonceError when unknown."""
    algo = name.strip().lower() if isinstance(name, str) else name
    if algo not in _ALGORITHMS:
        raise NonceError(f"algorithm: unknown {name!r} (known: {', '.join(_ALGORITHMS)})")
    return algo


def curve_order(curve: int | str) -> int:
    """Group order n for a curve name, or the value itself when given an int."""
    if isinstance(curve, bool):
        raise NonceError("curve: bool is not an order")
    if isinstance(curve, int):
        if curve <= 1:
            raise NonceError(f"curve: order must be > 1, got {curve}")
        return curve
    if not isinstance(curve, str):
        raise NonceError(f"curve: unsupported type {type(curve).__name__}")
    text = curve.strip().lower()
    key = text.replace("-", "_")
    if key in _CURVE_ORDERS:
        return _CURVE_ORDERS[key]
    # A numeric string is an order, so the CLI can take `--curve 0x...` too.
    if text.startswith("0x"):
        return curve_order(_to_int(text, "curve"))
    if text.isdigit():
        return curve_order(int(text, 10))
    known = ", ".join(sorted(_CURVE_ORDERS))
    raise NonceError(f"curve: unknown {curve!r} (known: {known}); pass n as int")


def compute_nonce(
    r: int | str | bytes,
    s: int | str | bytes,
    x: int | str | bytes,
    e: int | str | bytes,
    algorithm: str,
    curve: int | str,
    revision: float = 1.38,
) -> int:
    """Recover the nonce k of one signature from a known private key.

    Args:
        r: Signature r component.
        s: Signature s component.
        x: Private key.
        e: Digest: int, hex string or bytes. ECDAA hashes the bytes as given
            (hex preserves leading zeros, ints are minimal big-endian). ECDSA
            truncates a digest longer than n, which needs hex or bytes.
        algorithm: One of ``ecdsa``, ``ecschnorr``, ``sm2``, ``ecdaa``.
        curve: Curve name from the table or the group order n as an int.
        revision: TPM library spec revision, kept for API compatibility; no
            formula currently branches on it.

    Returns:
        The nonce k in ``[0, n-1]``.

    Raises:
        NonceError: On out-of-range scalars, a non-invertible s (ECDSA), an
            unknown algorithm or curve, or a malformed digest.
    """
    n = curve_order(curve)
    r = _to_int(r, "r")
    s = _to_int(s, "s")
    x = _to_int(x, "x")

    if not 0 <= r < n:
        raise NonceError(f"r: out of range [0, n): {r}")
    if not 0 <= s < n:
        raise NonceError(f"s: out of range [0, n): {s}")
    if not 0 < x < n:
        raise NonceError(f"x: out of range (0, n): {x}")

    algo = _algorithm(algorithm)

    if algo == "ecdsa":
        # s must be invertible for k = s^-1 (e + r x) mod n.
        if s == 0 or math.gcd(s, n) != 1:
            raise NonceError(f"s: not invertible modulo n (gcd={math.gcd(s, n)})")
        digest = _ecdsa_digest(e, n)
        return (pow(s, -1, n) * (digest + (r * x) % n) % n) % n

    if algo == "ecschnorr":
        # TPM ECSchnorr: s = k + r x  ->  k = s - r x.
        return (s - (r * x) % n) % n

    if algo == "sm2":
        # SM2: s = (k - r x) / (1 + x)  ->  k = s + s x + r x.
        return (s + (s * x) % n + (r * x) % n) % n

    # ECDAA: h = H(r || e) mod n, s = k + h x  ->  k = s - h x.
    hasher = hashlib.sha256()
    hasher.update(r.to_bytes((n.bit_length() + 7) // 8, "big"))
    hasher.update(_to_bytes(e))
    h = int.from_bytes(hasher.digest(), "big") % n
    return (s - h * x) % n


def _same_signature(algo: str, n: int, s1: int, s2: int) -> bool:
    """Is s2 a copy of s1? ECDSA (r, n - s) is the malleable twin of (r, s)."""
    return s1 == s2 or (algo == "ecdsa" and (s1 + s2) % n == 0)


def _nonce_bias(n: int, nonces: list[int], bias_bits: int) -> Finding | None:
    """Flag a batch whose nonces are all short, raw or after low-s folding.

    A low-s signer turns k into n - k for about half the signatures, so short
    nonces show up at both ends of [1, n); min(k, n - k) brings them together.
    """
    longest = max(nonces)
    folded = max(min(k, n - k) for k in nonces)
    if longest >= n >> bias_bits and folded >= (n // 2) >> bias_bits:
        return None
    detail = f"{len(nonces)} nonces, longest {folded.bit_length()} bits vs {n.bit_length()}-bit n"
    return Finding("nonce_bias", detail)


def audit(
    records: Iterable[SignatureRecord],
    *,
    min_bias_samples: int = 16,
    bias_bits: int = 1,
) -> list[Finding]:
    """Flag nonce reuse, repeats, zero nonces and aggregate short-nonce bias.

    A malformed record becomes a ``record_invalid`` finding and the rest of
    the batch is still checked. Without a key, ECSchnorr reuse across digests
    is not detectable: its r hashes the digest in.

    Args:
        records: Signatures to inspect.
        min_bias_samples: Per-curve sample count before bias is judged.
        bias_bits: Flag when every recovered nonce is at least this many bits
            shorter than n. With honest nonces the chance is ~2^-bias_bits
            per sample, so only a whole batch of short nonces trips it.

    Returns:
        Findings in record order.
    """
    findings: list[Finding] = []
    seen_r: dict[tuple[str, int, int], int] = {}
    seen_k: dict[tuple[int, int], int] = {}
    nonces: dict[int, list[int]] = {}

    for index, record in enumerate(records):
        try:
            n = curve_order(record.curve)
            r = _to_int(record.r, "r")
            s = _to_int(record.s, "s")
            digest = _to_int(record.e, "e")
            algo = _algorithm(record.algorithm)
        except NonceError as exc:
            findings.append(Finding(_INVALID, f"record {index}: {exc}"))
            continue

        # Same kG.x means the same nonce was used; a different s rules out a
        # copy of the same signature. SM2 hides kG.x in r = e + kG.x.
        point = (algo, n, (r - digest) % n if algo == "sm2" else r)
        previous = seen_r.get(point)
        if previous is not None and not _same_signature(algo, n, previous, s):
            findings.append(Finding("nonce_reuse", f"record {index}: r repeats with a different s"))
        seen_r[point] = s

        if record.key is None:
            continue

        try:
            k = compute_nonce(r, s, record.key, record.e, algo, n)
        except NonceError as exc:
            findings.append(Finding(_INVALID, f"record {index}: {exc}"))
            continue
        if k == 0:
            findings.append(Finding("nonce_zero", f"record {index}: recovered k = 0"))
            continue

        previous_k = seen_k.get((n, k))
        if previous_k is not None and previous_k != digest:
            findings.append(
                Finding("nonce_repeat", f"record {index}: nonce repeats across digests")
            )
        seen_k[(n, k)] = digest
        nonces.setdefault(n, []).append(k)

    for n, recovered in nonces.items():
        if len(recovered) < min_bias_samples:
            continue
        bias = _nonce_bias(n, recovered, bias_bits)
        if bias is not None:
            findings.append(bias)
    return findings


def _cmd_recover(args: argparse.Namespace) -> int:
    try:
        k = compute_nonce(
            args.r, args.s, args.key, args.e, args.algorithm, args.curve, args.revision
        )
    except NonceError as exc:
        print(exc, file=sys.stderr)
        return _EXIT_UNCHECKED
    print(f"{k:x}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    records: list[SignatureRecord] = []
    skipped = False
    for lineno, line in enumerate(args.path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = json.loads(line)
            records.append(SignatureRecord(**fields))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"{args.path}:{lineno}: skipped: {exc}", file=sys.stderr)
            skipped = True

    status = _EXIT_UNCHECKED if skipped or not records else _EXIT_CLEAN
    for finding in audit(records, min_bias_samples=args.min_bias_samples, bias_bits=args.bias_bits):
        if finding.kind == _INVALID:
            print(f"{args.path}: {finding.kind}: {finding.detail}", file=sys.stderr)
            status = status or _EXIT_UNCHECKED
            continue
        print(f"{finding.kind}: {finding.detail}")
        status = _EXIT_FINDINGS
    return status


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    recover = sub.add_parser("recover", help="recover one nonce")
    recover.add_argument("--algorithm", default="ecdsa", choices=_ALGORITHMS)
    recover.add_argument("--curve", default="nist_p256", help="curve name or order n (int)")
    recover.add_argument("--revision", type=float, default=1.38)
    recover.add_argument("--key", required=True, help="private key")
    recover.add_argument("--r", required=True)
    recover.add_argument("--s", required=True)
    recover.add_argument("--e", required=True, help="digest")
    recover.set_defaults(func=_cmd_recover)

    audit_cmd = sub.add_parser("audit", help="audit a JSONL signature batch")
    audit_cmd.add_argument("path", type=Path)
    audit_cmd.add_argument("--min-bias-samples", type=int, default=16)
    audit_cmd.add_argument("--bias-bits", type=int, default=1)
    audit_cmd.set_defaults(func=_cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
