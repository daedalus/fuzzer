# Handover: port candidates from `../misc/` catalog (2026-09-21)

## Ask

Survey `/home/dclavijo/my_code/misc/` (bitcoin/crypto/math/networking/security/
sysadmin/utils — ~110 sources) and plan what slots into the fuzzer. Sibling:
`docs/handover/handover_math_port_plan_2026-09-21.md`.

## Filter applied

The fuzzer already reimplements the machinery most of `../misc/` demos, so
most candidates die at triage:

- **CRC tables** (`crypto/crc_make_tables.py`) — redundant: `core/berlekamp_massey.py`
  already *recovers* CRC polynomials from `(data, checksum)` pairs, `core/crc32.py`
  is the single CRC-32 dispatch point (poly override), `core/int_checksum_solver.py`
  handles the Z/NZ family, `core/field_constraints.py` solves self-referential
  CRCs over GF(2). A table generator adds nothing.
- **GF(2) bit-matrix transpose** (`utils/bitshuffle.py`) — redundant:
  `core/randomness.py:_batch_gf2_rank` is already a vectorized numpy pass over
  uint64 bitmask rows.
- **RC4/LFSR/SHA-256/XOR-cipher** (`rc4prng.py`, `lfsr.py`, `simple_sha256.py`,
  `simplecrypt.py`) — `hashlib` is C-level; `prng_state_recovery.py` already
  recovers the LFSR family; `xor_map_solver.py` already solves XOR-bitmask maps
  (stronger than `simplecrypt`).
- **ECC/RSA tooling** — covered by math-plan P1 (Montgomery/Barrett → secp256k1)
  and the in-tree DER/ASN.1 mutator (`core/mutations/der.py`).
- **RLL/re-encode code tables** (`math/RLL.py`), sysadmin/networking/bitcoin
  tools, `integerencoder`/`swapbytes`/`branchless` trivialities — no consumer.

## Ranked integrations

The real gap: `../misc/`'s value is **binary-format descriptors** the fuzzer has
no structure-aware mutator for yet. The in-tree family (`mutations/png.py`,
`der.py`, `structured.py`) is per-format with a sniffer gate; `der.py` is the
shape to copy (parser + length/tag mutations, `RandPool`, depth caps, no live
`Fuzzer` dependency).

### P1. DNS structure-aware mutator → `core/mutations/dns.py`

Reference: `networking/dnsreceiver.py` (header `!6H`, qname label walk, `0xC0`
compression pointers). No in-tree DNS target — mutator is sniffer-gated and
activates whenever the user fuzzes a DNS parser (dnsmasq/unbound/bind).

- Sniffer: ≥12 bytes, valid qname label walk without overflow, QDCOUNT ≥ 1,
  QTYPE/QCLASS nonzero.
- Mutations: QDCOUNT↔ANCOUNT/NSCOUNT/ARCOUNT boundary shifts, `0xC0` compression
  pointer rewrites, label-length peels, per-section length congruence,
  header flag flips.

### P2. OpenSSH key structure mutator → `core/mutations/ssh.py`

Reference: `security/ssh_id_rsa_pub_test.py` (base64 → length-prefixed field
walk: key type, exponent, modulus).

- Sniffer: `"ssh-rsa "`/`"ssh-ed25519 "`/`ecdsa-sha2-` base64, or PEM
  `-----BEGIN.*PRIVATE`.
- Mutations: length-prefix vs. actual-field-length mismatches, exponent/modulus
  splicing, type-string flips. Reuse `der.py` helpers for the private-key blob.

### P3. bencode structure mutator → `core/mutations/bencode.py`

Reference: `utils/test_bencode.py`. `i<n>e`, `<n>:<bytes>`, `l…e`, `d…e`.

- Sniffer: leading `d`/`l` with a clean recursive parse.
- Core invariant mutation: `<len>:` prefix must disagree with actual byte count —
  the classic torrent bencode parser bug family. Depth cap like `MAX_DER_DEPTH`.

### P4 (defer). FindAES → `target_profiler` AES key-schedule mining

Reference: `crypto/findaes.py` (sliding GF(2^8) scan for AES-128/192/256 key
schedules). Augment `core/target_profiler.py` constant mining to flag
S-box/key-schedule patterns so format/cmplog ops know the target does symmetric
crypto. Investigative — needs a case study on a real AES target before
committing; `findaes.py` also has license/copy questions (GPLv3) so this would
be a from-scratch reimplementation.

## Shared wiring (P1–P3)

Per Hard Rule 12 — register each in `core/operator_registry.py` only: name in its
`_CATEGORIES` band + sniffer predicate in `_AVAILABLE`. Dispatch, ops list,
scheduler arms derive from `REGISTRY`. Each mutator: `RandPool`-driven (Rule 16),
stdlib/numpy only (Rule 51).

## Verification per mutator

- Falsification test: non-matching input (wrong header / truncated / garbage)
  falls back to flat-byte mutation via the sniffer gate.
- Adversarial test: adversarial-but-legal input (deep nesting, wild counts,
  huge labels) never crashes the mutator or exceeds depth caps.
- Scripted RNG determinism (Rule 39, `tests/support/scripted_rng.py`); derive
  expected outputs from arithmetic, not literals.
- `lizard --CCN=15` on each new file (Rule 44); profile to confirm no hot-path
  regression (Rule 41).

## Rejected (with reason above)

`crc_make_tables.py`, `bitshuffle.py`, `simple_sha256.py`, `rc4prng.py`,
`lfsr.py`, `simplecrypt.py`, all ECC/RSA miners, `RLL.py`, `bittorrent parser`
strictly; every sysadmin/networking/bitcoin tool.

## Sequencing

P1 → P2 → P3 (all standalone modules + registry rows + tests), then P4 only on
profile/case-study evidence. Each step: TODO first, regression + falsification +
adversarial tests, suite for affected files, `ruff format/check`, docs, commit.

## License note

All three P1–P3 mutators are reimplementations of *format layouts* (RFC 1035,
RFC 4253, BEP-0003) written from scratch against `der.py` conventions — no
GPLv3 code vendored from `../misc/`.
