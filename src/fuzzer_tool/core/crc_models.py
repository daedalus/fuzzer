"""Catalogue of published CRCs, and every CRC of one buffer in two passes.

A CRC is a remainder modulo its polynomial P. The remainder modulo a product
of polynomials determines the remainder modulo each factor, so one pass per
input bit order replaces one pass per model::

    data --mod P1*P2*...*Pk--> R --mod Pi--> ri --init, reflect, xor--> crc i

Values are polynomials with the highest power in the top bit (reflected
models are bit-reversed at the edges only).

The rows were checked against two independent packages (crccheck, anycrc);
``check`` is the published CRC of ``b"123456789"``.
"""

from __future__ import annotations

from functools import cache, cached_property, lru_cache

from fuzzer_tool.core.berlekamp_massey import compute_checksum
from fuzzer_tool.core.crc32 import crc32_ieee

# Bit-reversed value of every byte.
_REV8 = bytes(int(f"{b:08b}"[::-1], 2) for b in range(256))

# Longer inputs skip the catalogue pass (~0.2 us per byte).
SCAN_MAX = 1 << 16
# all_crcs results kept: at most SCANS * SCAN_MAX bytes of inputs.
_SCANS = 64

# compute_checksum's byte loop needs at least a byte-wide register.
_MIN_ENGINE_WIDTH = 8


def _reverse(value: int, width: int) -> int:
    return int(f"{value:0{width}b}"[::-1], 2)


class _Reducer:
    """Remainder of a byte string modulo one polynomial, a byte per step."""

    def __init__(self, full: int) -> None:
        self.degree = full.bit_length() - 1
        self._mask = (1 << self.degree) - 1
        table = [0]
        value = full ^ (1 << self.degree)  # x^degree
        for _ in range(8):
            table += [t ^ value for t in table]
            value <<= 1
            if value >> self.degree:
                value ^= full
        self._table = table  # b * x^degree, for every byte b

    def reduce(self, data: bytes) -> int:
        mask, degree, table = self._mask, self.degree, self._table
        reg = 0
        for byte in data:
            reg = reg << 8 | byte
            # A narrow register can owe two steps: at most 8 bits overflow.
            reg = (reg & mask) ^ table[reg >> degree]
        return reg


@cache
def _reducer(full: int) -> _Reducer:
    return _Reducer(full)


class CrcModel:
    """One CRC in the usual parameters (normal-form polynomial, no top bit)."""

    def __init__(
        self,
        name: str,
        width: int,
        poly: int,
        init: int,
        refin: bool,
        refout: bool,
        xorout: int,
        check: int | None = None,
    ) -> None:
        self.name = name
        self.width = width
        self.poly = poly
        self.init = init
        self.refin = refin
        self.refout = refout
        self.xorout = xorout
        self.check = check
        self.full = 1 << width | poly

    def __repr__(self) -> str:
        return f"CrcModel({self.name})"

    # ── arithmetic modulo the polynomial ─────────────────────────────

    def mul(self, a: int, b: int) -> int:
        """a * b modulo the polynomial."""
        out = 0
        while b:
            if b & 1:
                out ^= a
            b >>= 1
            a <<= 1
            if a >> self.width:
                a ^= self.full
        return out

    def _squares(self, base: int) -> tuple[int, ...]:
        """base^(2^k): enough for any bit count of a 64-bit length."""
        powers = [base]
        for _ in range(66):
            powers.append(self.mul(powers[-1], powers[-1]))
        return tuple(powers)

    @cached_property
    def _x_squares(self) -> tuple[int, ...]:
        # x itself, reduced (matters only for a 1-bit polynomial).
        return self._squares(2)

    @cached_property
    def _inv_squares(self) -> tuple[int, ...]:
        # P is odd, so x * (P >> 1) = P - 1 = 1 modulo P.
        return self._squares(self.full >> 1)

    def _scale(self, value: int, squares: tuple[int, ...], exponent: int) -> int:
        k = 0
        while exponent:
            if exponent & 1:
                value = self.mul(value, squares[k])
            exponent >>= 1
            k += 1
        return value

    def shift(self, value: int, nbytes: int) -> int:
        """value * x^(8 * nbytes): the register after *nbytes* zero bytes."""
        return self._scale(value, self._x_squares, 8 * nbytes)

    def unshift(self, value: int, nbytes: int) -> int:
        """Inverse of :meth:`shift`."""
        return self._scale(value, self._inv_squares, 8 * nbytes)

    @cached_property
    def _bit_powers(self) -> list[int]:
        return [self.poly]  # x^width; grown on demand

    def bit_effect(self, power: int) -> int:
        """Register change from the message bit *power* places before the end."""
        powers = self._bit_powers
        while len(powers) <= power:
            value = powers[-1] << 1
            powers.append(value ^ self.full if value >> self.width else value)
        return powers[power]

    # ── CRC values ───────────────────────────────────────────────────

    def register_diff(self, a: int, b: int) -> int:
        """Difference of two CRC values, as a register polynomial."""
        diff = a ^ b
        return _reverse(diff, self.width) if self.refout else diff

    def finish(self, remainder: int, nbytes: int) -> int:
        """CRC of an *nbytes* message whose polynomial has this remainder."""
        reg = self.mul(remainder, self.poly)
        if self.init:
            reg ^= self.shift(self.init, nbytes)
        if self.refout:
            reg = _reverse(reg, self.width)
        return reg ^ self.xorout

    def crc(self, data: bytes) -> int:
        """CRC of *data*."""
        if self is CRC32:
            return crc32_ieee(data)
        if self.width < _MIN_ENGINE_WIDTH:
            message = data.translate(_REV8) if self.refin else data
            return self.finish(_wide_reduce(self.full, message), len(data))

        poly, init = self.poly, self.init
        if self.refin:
            poly, init = _reverse(poly, self.width), _reverse(init, self.width)
        return compute_checksum(
            data, poly, self.width, init, self.xorout, self.refin, self.refin != self.refout
        )


def _wide_reduce(full: int, data: bytes) -> int:
    """Remainder modulo a polynomial of degree < 8, via a multiple of degree >= 8."""
    wide = full << 8
    # x^8 * P is a multiple of P: reduce by it first, then by hand.
    value = _reducer(wide).reduce(data)
    degree = full.bit_length() - 1
    while value.bit_length() > degree:
        value ^= full << (value.bit_length() - 1 - degree)
    return value


# name, width, poly, init, refin, refout, xorout, check
# fmt: off
_ROWS: tuple[tuple[str, int, int, int, bool, bool, int, int], ...] = (
    ("CRC-3/GSM", 3, 0x3, 0x0, False, False, 0x7, 0x4),
    ("CRC-3/ROHC", 3, 0x3, 0x7, True, True, 0x0, 0x6),
    ("CRC-4/G-704", 4, 0x3, 0x0, True, True, 0x0, 0x7),
    ("CRC-4/INTERLAKEN", 4, 0x3, 0xF, False, False, 0xF, 0xB),
    ("CRC-5/EPC-C1G2", 5, 0x09, 0x09, False, False, 0x00, 0x00),
    ("CRC-5/G-704", 5, 0x15, 0x00, True, True, 0x00, 0x07),
    ("CRC-5/USB", 5, 0x05, 0x1F, True, True, 0x1F, 0x19),
    ("CRC-6/CDMA2000-A", 6, 0x27, 0x3F, False, False, 0x00, 0x0D),
    ("CRC-6/CDMA2000-B", 6, 0x07, 0x3F, False, False, 0x00, 0x3B),
    ("CRC-6/DARC", 6, 0x19, 0x00, True, True, 0x00, 0x26),
    ("CRC-6/G-704", 6, 0x03, 0x00, True, True, 0x00, 0x06),
    ("CRC-6/GSM", 6, 0x2F, 0x00, False, False, 0x3F, 0x13),
    ("CRC-7/MMC", 7, 0x09, 0x00, False, False, 0x00, 0x75),
    ("CRC-7/ROHC", 7, 0x4F, 0x7F, True, True, 0x00, 0x53),
    ("CRC-7/UMTS", 7, 0x45, 0x00, False, False, 0x00, 0x61),
    ("CRC-8/AUTOSAR", 8, 0x2F, 0xFF, False, False, 0xFF, 0xDF),
    ("CRC-8/BLUETOOTH", 8, 0xA7, 0x00, True, True, 0x00, 0x26),
    ("CRC-8/CDMA2000", 8, 0x9B, 0xFF, False, False, 0x00, 0xDA),
    ("CRC-8/DARC", 8, 0x39, 0x00, True, True, 0x00, 0x15),
    ("CRC-8/DVB-S2", 8, 0xD5, 0x00, False, False, 0x00, 0xBC),
    ("CRC-8/GSM-A", 8, 0x1D, 0x00, False, False, 0x00, 0x37),
    ("CRC-8/GSM-B", 8, 0x49, 0x00, False, False, 0xFF, 0x94),
    ("CRC-8/HITAG", 8, 0x1D, 0xFF, False, False, 0x00, 0xB4),
    ("CRC-8/I-432-1", 8, 0x07, 0x00, False, False, 0x55, 0xA1),
    ("CRC-8/I-CODE", 8, 0x1D, 0xFD, False, False, 0x00, 0x7E),
    ("CRC-8/LTE", 8, 0x9B, 0x00, False, False, 0x00, 0xEA),
    ("CRC-8/MAXIM-DOW", 8, 0x31, 0x00, True, True, 0x00, 0xA1),
    ("CRC-8/MIFARE-MAD", 8, 0x1D, 0xC7, False, False, 0x00, 0x99),
    ("CRC-8/NRSC-5", 8, 0x31, 0xFF, False, False, 0x00, 0xF7),
    ("CRC-8/OPENSAFETY", 8, 0x2F, 0x00, False, False, 0x00, 0x3E),
    ("CRC-8/ROHC", 8, 0x07, 0xFF, True, True, 0x00, 0xD0),
    ("CRC-8/SAE-J1850", 8, 0x1D, 0xFF, False, False, 0xFF, 0x4B),
    ("CRC-8/SMBUS", 8, 0x07, 0x00, False, False, 0x00, 0xF4),
    ("CRC-8/TECH-3250", 8, 0x1D, 0xFF, True, True, 0x00, 0x97),
    ("CRC-8/WCDMA", 8, 0x9B, 0x00, True, True, 0x00, 0x25),
    ("CRC-10/ATM", 10, 0x233, 0x000, False, False, 0x000, 0x199),
    ("CRC-10/CDMA2000", 10, 0x3D9, 0x3FF, False, False, 0x000, 0x233),
    ("CRC-10/GSM", 10, 0x175, 0x000, False, False, 0x3FF, 0x12A),
    ("CRC-11/FLEXRAY", 11, 0x385, 0x01A, False, False, 0x000, 0x5A3),
    ("CRC-11/UMTS", 11, 0x307, 0x000, False, False, 0x000, 0x061),
    ("CRC-12/CDMA2000", 12, 0xF13, 0xFFF, False, False, 0x000, 0xD4D),
    ("CRC-12/DECT", 12, 0x80F, 0x000, False, False, 0x000, 0xF5B),
    ("CRC-12/GSM", 12, 0xD31, 0x000, False, False, 0xFFF, 0xB34),
    ("CRC-12/UMTS", 12, 0x80F, 0x000, False, True, 0x000, 0xDAF),
    ("CRC-13/BBC", 13, 0x1CF5, 0x0000, False, False, 0x0000, 0x04FA),
    ("CRC-14/DARC", 14, 0x0805, 0x0000, True, True, 0x0000, 0x082D),
    ("CRC-14/GSM", 14, 0x202D, 0x0000, False, False, 0x3FFF, 0x30AE),
    ("CRC-15/CAN", 15, 0x4599, 0x0000, False, False, 0x0000, 0x059E),
    ("CRC-15/MPT1327", 15, 0x6815, 0x0000, False, False, 0x0001, 0x2566),
    ("CRC-16/ARC", 16, 0x8005, 0x0000, True, True, 0x0000, 0xBB3D),
    ("CRC-16/CDMA2000", 16, 0xC867, 0xFFFF, False, False, 0x0000, 0x4C06),
    ("CRC-16/CMS", 16, 0x8005, 0xFFFF, False, False, 0x0000, 0xAEE7),
    ("CRC-16/DDS-110", 16, 0x8005, 0x800D, False, False, 0x0000, 0x9ECF),
    ("CRC-16/DECT-R", 16, 0x0589, 0x0000, False, False, 0x0001, 0x007E),
    ("CRC-16/DECT-X", 16, 0x0589, 0x0000, False, False, 0x0000, 0x007F),
    ("CRC-16/DNP", 16, 0x3D65, 0x0000, True, True, 0xFFFF, 0xEA82),
    ("CRC-16/EN-13757", 16, 0x3D65, 0x0000, False, False, 0xFFFF, 0xC2B7),
    ("CRC-16/GENIBUS", 16, 0x1021, 0xFFFF, False, False, 0xFFFF, 0xD64E),
    ("CRC-16/GSM", 16, 0x1021, 0x0000, False, False, 0xFFFF, 0xCE3C),
    ("CRC-16/IBM-3740", 16, 0x1021, 0xFFFF, False, False, 0x0000, 0x29B1),
    ("CRC-16/IBM-SDLC", 16, 0x1021, 0xFFFF, True, True, 0xFFFF, 0x906E),
    ("CRC-16/ISO-IEC-14443-3-A", 16, 0x1021, 0xC6C6, True, True, 0x0000, 0xBF05),
    ("CRC-16/KERMIT", 16, 0x1021, 0x0000, True, True, 0x0000, 0x2189),
    ("CRC-16/LJ1200", 16, 0x6F63, 0x0000, False, False, 0x0000, 0xBDF4),
    ("CRC-16/M17", 16, 0x5935, 0xFFFF, False, False, 0x0000, 0x772B),
    ("CRC-16/MAXIM-DOW", 16, 0x8005, 0x0000, True, True, 0xFFFF, 0x44C2),
    ("CRC-16/MCRF4XX", 16, 0x1021, 0xFFFF, True, True, 0x0000, 0x6F91),
    ("CRC-16/MODBUS", 16, 0x8005, 0xFFFF, True, True, 0x0000, 0x4B37),
    ("CRC-16/NRSC-5", 16, 0x080B, 0xFFFF, True, True, 0x0000, 0xA066),
    ("CRC-16/OPENSAFETY-A", 16, 0x5935, 0x0000, False, False, 0x0000, 0x5D38),
    ("CRC-16/OPENSAFETY-B", 16, 0x755B, 0x0000, False, False, 0x0000, 0x20FE),
    ("CRC-16/PROFIBUS", 16, 0x1DCF, 0xFFFF, False, False, 0xFFFF, 0xA819),
    ("CRC-16/RIELLO", 16, 0x1021, 0xB2AA, True, True, 0x0000, 0x63D0),
    ("CRC-16/SPI-FUJITSU", 16, 0x1021, 0x1D0F, False, False, 0x0000, 0xE5CC),
    ("CRC-16/T10-DIF", 16, 0x8BB7, 0x0000, False, False, 0x0000, 0xD0DB),
    ("CRC-16/TELEDISK", 16, 0xA097, 0x0000, False, False, 0x0000, 0x0FB3),
    ("CRC-16/TMS37157", 16, 0x1021, 0x89EC, True, True, 0x0000, 0x26B1),
    ("CRC-16/UMTS", 16, 0x8005, 0x0000, False, False, 0x0000, 0xFEE8),
    ("CRC-16/USB", 16, 0x8005, 0xFFFF, True, True, 0xFFFF, 0xB4C8),
    ("CRC-16/XMODEM", 16, 0x1021, 0x0000, False, False, 0x0000, 0x31C3),
    ("CRC-17/CAN-FD", 17, 0x1685B, 0x00000, False, False, 0x00000, 0x04F03),
    ("CRC-21/CAN-FD", 21, 0x102899, 0x000000, False, False, 0x000000, 0x0ED841),
    ("CRC-24/BLE", 24, 0x00065B, 0x555555, True, True, 0x000000, 0xC25A56),
    ("CRC-24/FLEXRAY-A", 24, 0x5D6DCB, 0xFEDCBA, False, False, 0x000000, 0x7979BD),
    ("CRC-24/FLEXRAY-B", 24, 0x5D6DCB, 0xABCDEF, False, False, 0x000000, 0x1F23B8),
    ("CRC-24/INTERLAKEN", 24, 0x328B63, 0xFFFFFF, False, False, 0xFFFFFF, 0xB4F3E6),
    ("CRC-24/LTE-A", 24, 0x864CFB, 0x000000, False, False, 0x000000, 0xCDE703),
    ("CRC-24/LTE-B", 24, 0x800063, 0x000000, False, False, 0x000000, 0x23EF52),
    ("CRC-24/OPENPGP", 24, 0x864CFB, 0xB704CE, False, False, 0x000000, 0x21CF02),
    ("CRC-24/OS-9", 24, 0x800063, 0xFFFFFF, False, False, 0xFFFFFF, 0x200FA5),
    ("CRC-30/CDMA", 30, 0x2030B9C7, 0x3FFFFFFF, False, False, 0x3FFFFFFF, 0x04C34ABF),
    ("CRC-31/PHILIPS", 31, 0x04C11DB7, 0x7FFFFFFF, False, False, 0x7FFFFFFF, 0x0CE9E46C),
    ("CRC-32/AIXM", 32, 0x814141AB, 0x00000000, False, False, 0x00000000, 0x3010BF7F),
    ("CRC-32/AUTOSAR", 32, 0xF4ACFB13, 0xFFFFFFFF, True, True, 0xFFFFFFFF, 0x1697D06A),
    ("CRC-32/BASE91-D", 32, 0xA833982B, 0xFFFFFFFF, True, True, 0xFFFFFFFF, 0x87315576),
    ("CRC-32/BZIP2", 32, 0x04C11DB7, 0xFFFFFFFF, False, False, 0xFFFFFFFF, 0xFC891918),
    ("CRC-32/CD-ROM-EDC", 32, 0x8001801B, 0x00000000, True, True, 0x00000000, 0x6EC2EDC4),
    ("CRC-32/CKSUM", 32, 0x04C11DB7, 0x00000000, False, False, 0xFFFFFFFF, 0x765E7680),
    ("CRC-32/ISCSI", 32, 0x1EDC6F41, 0xFFFFFFFF, True, True, 0xFFFFFFFF, 0xE3069283),
    ("CRC-32/ISO-HDLC", 32, 0x04C11DB7, 0xFFFFFFFF, True, True, 0xFFFFFFFF, 0xCBF43926),
    ("CRC-32/JAMCRC", 32, 0x04C11DB7, 0xFFFFFFFF, True, True, 0x00000000, 0x340BC6D9),
    ("CRC-32/MEF", 32, 0x741B8CD7, 0xFFFFFFFF, True, True, 0x00000000, 0xD2C22F51),
    ("CRC-32/MPEG-2", 32, 0x04C11DB7, 0xFFFFFFFF, False, False, 0x00000000, 0x0376E6E7),
    ("CRC-32/XFER", 32, 0x000000AF, 0x00000000, False, False, 0x00000000, 0xBD0BE338),
    ("CRC-40/GSM", 40, 0x0004820009, 0x0000000000, False, False, 0xFFFFFFFFFF, 0xD4164FC646),
    ("CRC-64/ECMA-182", 64, 0x42F0E1EBA9EA3693, 0x0000000000000000, False, False, 0x0000000000000000, 0x6C40DF5F0B497347),
    ("CRC-64/GO-ISO", 64, 0x000000000000001B, 0xFFFFFFFFFFFFFFFF, True, True, 0xFFFFFFFFFFFFFFFF, 0xB90956C775A41001),
    ("CRC-64/MS", 64, 0x259C84CBA6426349, 0xFFFFFFFFFFFFFFFF, True, True, 0x0000000000000000, 0x75D4B74F024ECEEA),
    ("CRC-64/NVME", 64, 0xAD93D23594C93659, 0xFFFFFFFFFFFFFFFF, True, True, 0xFFFFFFFFFFFFFFFF, 0xAE8B14860A799888),
    ("CRC-64/REDIS", 64, 0xAD93D23594C935A9, 0x0000000000000000, True, True, 0x0000000000000000, 0xE9C6D914C4B8D9CA),
    ("CRC-64/WE", 64, 0x42F0E1EBA9EA3693, 0xFFFFFFFFFFFFFFFF, False, False, 0xFFFFFFFFFFFFFFFF, 0x62EC59E3F1A4F00A),
    ("CRC-64/XZ", 64, 0x42F0E1EBA9EA3693, 0xFFFFFFFFFFFFFFFF, True, True, 0xFFFFFFFFFFFFFFFF, 0x995DC9BBDF1939FA),
)
# fmt: on

CATALOGUE = tuple(CrcModel(*row) for row in _ROWS)
BY_NAME = {model.name: model for model in CATALOGUE}
CRC32 = next(m for m in CATALOGUE if (m.width, m.check) == (32, 0xCBF43926))


def from_active(active: tuple[int | None, int, int, int, bool, bool]) -> CrcModel | None:
    """``crc32.get_active_model()`` as a model; None unless it was learned."""
    poly, width, init, xorout, refin, reverse_out = active
    if poly is None or not _MIN_ENGINE_WIDTH <= width <= 64:
        return None
    if refin:
        poly, init = _reverse(poly, width), _reverse(init, width)
    # Without a constant term x has no inverse: not a usable generator.
    if not poly & 1:
        return None
    return CrcModel("learned", width, poly, init, refin, refin != reverse_out, xorout)


def _clmul(a: int, b: int) -> int:
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
    return out


@cache
def _groups() -> tuple[tuple[bool, _Reducer, tuple[tuple[int, tuple[CrcModel, ...]], ...]], ...]:
    """Per input bit order: reducer of the product, and its factors with their models."""
    out = []
    for refin in (False, True):
        by_poly: dict[int, list[CrcModel]] = {}
        for model in CATALOGUE:
            if model.refin is refin:
                by_poly.setdefault(model.full, []).append(model)

        product = 1
        for full in by_poly:
            product = _clmul(product, full)
        factors = tuple((full, tuple(models)) for full, models in by_poly.items())
        out.append((refin, _Reducer(product), factors))
    return tuple(out)


@lru_cache(maxsize=_SCANS)
def all_crcs(data: bytes) -> tuple[tuple[CrcModel, int], ...]:
    """(model, CRC of *data*) for the catalogue; CRC-32 alone above ``SCAN_MAX``."""
    n = len(data)
    if n > SCAN_MAX:
        return ((CRC32, crc32_ieee(data)),)

    out = []
    for refin, product, factors in _groups():
        rest = product.reduce(data.translate(_REV8) if refin else data)
        packed = rest.to_bytes((product.degree + 7) // 8, "big")
        for full, models in factors:
            small = full.bit_length() - 1 < _MIN_ENGINE_WIDTH
            rem = _wide_reduce(full, packed) if small else _reducer(full).reduce(packed)
            out += [(model, model.finish(rem, n)) for model in models]
    return tuple(out)
