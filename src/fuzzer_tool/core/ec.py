"""Short-Weierstrass curve arithmetic: y^2 = x^3 + a*x + b over GF(p).

Affine, pure-int, no dependencies (Hard Rule 51). Enough for the EC
mutators to build valid, negated and known points; not constant time,
never used on secrets.

Both curves have p = 3 mod 4, so a square root is v^((p+1)/4).

Callers: :mod:`fuzzer_tool.core.mutations.ecdsa`.
"""

from typing import NamedTuple

Point = tuple[int, int] | None  # None: point at infinity


class Curve(NamedTuple):
    """Domain parameters (SEC 2 / FIPS 186-4)."""

    name: str
    p: int
    a: int
    b: int
    n: int  # group order
    gx: int
    gy: int

    @property
    def g(self) -> tuple[int, int]:
        return self.gx, self.gy


SECP256K1 = Curve(
    "secp256k1",
    p=2**256 - 2**32 - 977,
    a=0,
    b=7,
    n=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141,
    gx=0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    gy=0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)

_P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256 = Curve(
    "secp256r1",
    p=_P256_P,
    a=_P256_P - 3,
    b=0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
    n=0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
    gx=0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    gy=0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)

CURVES = (SECP256K1, P256)


def _rhs(c: Curve, x: int) -> int:
    return (x * x * x + c.a * x + c.b) % c.p


def on_curve(c: Curve, x: int, y: int) -> bool:
    """Coordinates in [0, p) and on the curve."""
    if not (0 <= x < c.p and 0 <= y < c.p):
        return False
    return y * y % c.p == _rhs(c, x)


def lift_x(c: Curve, x: int, odd: int) -> int | None:
    """y with parity *odd* for which (x, y) is on the curve, or None."""
    if not 0 <= x < c.p:
        return None
    v = _rhs(c, x)
    y = pow(v, (c.p + 1) // 4, c.p)
    if y * y % c.p != v:
        return None
    return y if (y & 1) == odd else (c.p - y) % c.p


def point_add(c: Curve, p1: Point, p2: Point) -> Point:
    """P1 + P2 (handles doubling and inverses)."""
    if p1 is None:
        return p2
    if p2 is None:
        return p1

    (x1, y1), (x2, y2) = p1, p2
    if x1 == x2 and (y1 + y2) % c.p == 0:
        return None

    # Tangent slope when doubling, chord slope otherwise.
    if p1 == p2:
        lam = (3 * x1 * x1 + c.a) * pow(2 * y1, -1, c.p) % c.p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, c.p) % c.p
    x3 = (lam * lam - x1 - x2) % c.p
    return x3, (lam * (x1 - x3) - y1) % c.p


def point_mul(c: Curve, k: int, pt: Point) -> Point:
    """k * P by double-and-add (variable time)."""
    acc: Point = None
    while k > 0:
        if k & 1:
            acc = point_add(c, acc, pt)
        pt = point_add(c, pt, pt)
        k >>= 1
    return acc
