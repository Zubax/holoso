"""
HIR algebraic strength reduction and constant folding. Every rewrite here is licensed by the fastmath charter in
DESIGN.md: the identities hold unconditionally for every value, and no rewrite may consult a numeric format
or decline because the datapath would answer differently.
"""

import logging
import math

from ._const import BoolConst, Const, FloatConst, IntConst
from ._copy import copy_node, rebuild
from ._scaling import (
    Exponent,
    Identity,
    Product,
    Rendering,
    Scaling,
    fused_scaling,
    read_scaling,
    rendering_of,
    scaled_node,
    scaling_of,
)
from .._util import Relation, ValueId
from ._ir import Hir, HirBuilder, Node, Operation, StateRead
from ._operators import (
    BoolAnd,
    BoolNot,
    BoolOr,
    BoolSelect,
    BoolXor,
    FloatAbs,
    FloatAdd,
    FloatComparison,
    FloatDiv,
    FloatFma,
    FloatHypot,
    FloatIsInf,
    FloatIsNegInf,
    FloatIsPosInf,
    FloatMul,
    FloatMulPow2,
    FloatNeg,
    FloatRounding,
    FloatSelect,
    FloatToInt,
    IntAbs,
    IntAdd,
    IntBwAnd,
    IntBwNot,
    IntBwOr,
    IntBwXor,
    IntComparison,
    IntDivFloor,
    IntMod,
    IntMul,
    IntMulPow2,
    IntNeg,
    IntSelect,
    IntShiftRight,
    IntSub,
    IntToFloat,
    NoNumber,
    Operator,
)

_logger = logging.getLogger(__name__)

_MUX = (FloatSelect, BoolSelect, IntSelect)  # the three scalar families share both universal mux identities


def _sole_operand(node: Node) -> ValueId:
    assert isinstance(node, Operation) and len(node.operands) == 1
    return node.operands[0]


def _int_pow2_exponent(c: int) -> int | None:
    """Return `k` if `c == 2**k` for a positive `c`, else `None`."""
    return c.bit_length() - 1 if c > 0 and c & (c - 1) == 0 else None


def run(hir: Hir) -> Hir:
    """
    Fold every constant expression, rewrite the fast-math float and integer identities, exact power-of-two scaling,
    constant division and the conversion round trips, and reduce the if-conversion muxes. All before hardware
    selection, and none of it minting a LEFT shift, whose count the machine-word substitution below MIR settles.
    """
    uses = hir.use_counts()
    # A slot that ends every transaction on its own live-in is never written, so it holds its reset value forever. The
    # front end cannot always see this: a branch the optimizer proves dead may be the only writer.
    unwritten = {
        slot.name: slot.reset_value
        for slot in hir.state_slots
        if isinstance(live_out := hir.nodes[slot.live_out], StateRead) and live_out.slot == slot.name
    }
    for name in unwritten:
        _logger.info("Strength reduction: slot %r is never written, so it reads as its reset value", name)
    known: dict[ValueId, Const] = {}  # constants this pass established, keyed by the id it built them under
    neg_of: dict[ValueId, ValueId] = {}  # both numeric families share it: an id names one node of one family
    complement_of: dict[ValueId, ValueId] = {}  # the integer and the boolean complement alike
    integral: set[ValueId] = set()  # integer-valued floats a rounding is the identity over (a constant one folds)

    def emit_const(builder: HirBuilder, const: Const) -> ValueId:
        new_id = builder.const_node(const)
        known[new_id] = const
        return new_id

    def emit_float_const(builder: HirBuilder, value: float) -> ValueId:
        return emit_const(builder, FloatConst(value))

    def emit_int_const(builder: HirBuilder, value: int) -> ValueId:
        return emit_const(builder, IntConst(value))

    def float_of(vid: ValueId) -> float | None:
        const = known.get(vid)
        return const.value if isinstance(const, FloatConst) else None

    def int_of(vid: ValueId) -> int | None:
        const = known.get(vid)
        return const.value if isinstance(const, IntConst) else None

    def involution(builder: HirBuilder, memo: dict[ValueId, ValueId], operator: Operator, value: ValueId) -> ValueId:
        """Apply a self-inverse operator: over one this pass already minted, the base answers instead of a new node."""
        base = memo.get(value)
        if base is not None:
            return base
        new_id = builder.operation(operator, [value])
        memo[new_id] = value
        return new_id

    def make_neg(builder: HirBuilder, value: ValueId) -> ValueId:
        return involution(builder, neg_of, FloatNeg(), value)

    def make_ineg(builder: HirBuilder, value: ValueId) -> ValueId:
        return involution(builder, neg_of, IntNeg(), value)

    def make_ibwnot(builder: HirBuilder, value: ValueId) -> ValueId:
        return involution(builder, complement_of, IntBwNot(), value)

    def make_bnot(builder: HirBuilder, value: ValueId) -> ValueId:
        return involution(builder, complement_of, BoolNot(), value)

    def opposites(a: ValueId, b: ValueId) -> bool:
        return neg_of.get(a) == b or neg_of.get(b) == a

    def complements(a: ValueId, b: ValueId) -> bool:
        return complement_of.get(a) == b or complement_of.get(b) == a

    def reduce_algebra(builder: HirBuilder, operator: Operator, operands: list[ValueId]) -> ValueId:
        """
        The shared fallback of the reductions, so no rewrite escapes it: absorbing, identity and repeated operands,
        and a constant operand settled on the right through the mirror, where an identity is read.
        """
        mirror = operator.mirror
        if mirror is not None and operands[0] in known and operands[1] not in known:
            operator, operands = mirror, [operands[1], operands[0], *operands[2:]]
        if operator.idempotent and operands[0] == operands[-1]:
            return operands[0]
        if operator.absorbing is not None and operator.absorbing in (known.get(operand) for operand in operands):
            return emit_const(builder, operator.absorbing)
        if operator.identity is not None and known.get(operands[-1]) == operator.identity:
            return operands[0]
        return builder.operation(operator, operands)

    def reduce_add(builder: HirBuilder, remap: dict[ValueId, ValueId], old_a: ValueId, old_b: ValueId) -> ValueId:
        # Reads the OLD graph for the same reason `reduce_mul` does: factoring needs each addend's own scaling.
        a, b = remap[old_a], remap[old_b]
        if opposites(a, b):
            return emit_float_const(builder, 0.0)
        factored = factor_common_scale(builder, remap, scaling(remap, old_a), scaling(remap, old_b))
        if factored is not None:
            return factored
        return reduce_algebra(builder, FloatAdd(), [a, b])

    def factor_common_scale(
        builder: HirBuilder,
        remap: dict[ValueId, ValueId],
        left: tuple[ValueId, Scaling] | None,
        right: tuple[ValueId, Scaling] | None,
    ) -> ValueId | None:
        """
        Two addends scaled by the same constant are one scaling of their sum, the sign riding the addition. Each is
        given as the value it scales, named in the old graph, and the scaling.

        Only at the SAME exponent, where the two scalings genuinely become one. Carrying an exponent step inside
        instead retires nothing: it swaps a multiply for a scaler and moves the multiply behind the addition.
        """
        if left is None or right is None:
            return None
        (base_a, sa), (base_b, sb) = left, right
        if (sa.significand, sa.k) != (sb.significand, sb.k):
            return None
        factor = sa.rendering()
        if factor is None:
            return None
        inner_a = remap[base_a]
        inner_b = emit_rendering(builder, remap[base_b], Rendering(Identity(), sa.negative != sb.negative))
        summed = (
            emit_float_const(builder, 0.0)
            if opposites(inner_a, inner_b)
            else reduce_algebra(builder, FloatAdd(), [inner_a, inner_b])
        )
        return emit_rendering(builder, summed, factor)

    def emit_rendering(builder: HirBuilder, base: ValueId, rendering: Rendering) -> ValueId:
        """A constant scaling's HIR shape over a value, whichever rewrite asked for it."""
        node = scaled_node(rendering.magnitude, base, lambda c: emit_float_const(builder, c))
        scaled = base if node is None else reduce_algebra(builder, node.operator, list(node.operands))
        return make_neg(builder, scaled) if rendering.negative else scaled

    def scale_or_multiply(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        """
        A written product by a constant takes the constant's own shape; by zero or an infinity it is a product. A
        negated factor negates the product, so `(-a)*b` and `a*b` are one multiplication and the sign is its reader's.
        """
        for const_side, other in ((b, a), (a, b)):
            scale = float_of(const_side)
            if scale is not None and (rendering := rendering_of(scale)) is not None:
                return emit_rendering(builder, other, rendering)
        product = reduce_algebra(builder, FloatMul(), [neg_of.get(a, a), neg_of.get(b, b)])
        return make_neg(builder, product) if (a in neg_of) != (b in neg_of) else product

    def scaling(remap: dict[ValueId, ValueId], old_id: ValueId) -> tuple[ValueId, Scaling] | None:
        """Composition stops at a layer another consumer still wants, since the caller replaces what it composes."""
        if known.get(remap[old_id]) is not None:
            return None  # a node the rebuild already answered is a constant, and folding owns it
        # Shape is read off the OLD graph and constant-ness off the REBUILT one: a fold this round may have made an
        # operand a constant.
        reading = read_scaling(hir, old_id, lambda operand: float_of(remap[operand]), lambda layer: uses[layer] == 1)
        return None if reading is None else (reading.base, reading.scaling)

    def reduce_scaling(builder: HirBuilder, remap: dict[ValueId, ValueId], vid: ValueId) -> ValueId | None:
        """
        The composed node replaces the outer one; the inner layers survive only while another consumer wants them. None
        where the node scales nothing.
        """
        reading = read_scaling(hir, vid, lambda operand: float_of(remap[operand]))
        if reading is None or len(reading.layers) < 2:
            return None
        rendering = reading.scaling.rendering()
        assert rendering is not None
        return emit_rendering(builder, remap[reading.base], rendering)

    def reduce_mul(
        builder: HirBuilder, remap: dict[ValueId, ValueId], vid: ValueId, old_a: ValueId, old_b: ValueId
    ) -> ValueId:
        composed = reduce_scaling(builder, remap, vid)
        return composed if composed is not None else scale_or_multiply(builder, remap[old_a], remap[old_b])

    def reduce_mul_pow2(
        builder: HirBuilder, remap: dict[ValueId, ValueId], vid: ValueId, old_a: ValueId, k: int
    ) -> ValueId:
        composed = reduce_scaling(builder, remap, vid)
        return composed if composed is not None else builder.operation(FloatMulPow2(k), [remap[old_a]])

    def reduce_fma(
        builder: HirBuilder, remap: dict[ValueId, ValueId], vid: ValueId, old_a: ValueId, old_b: ValueId, old_c: ValueId
    ) -> ValueId:
        """Read as the product and the sum it fuses, each offered the rule it would have met written apart."""
        a, b, c = remap[old_a], remap[old_b], remap[old_c]
        if a in known and b in known:
            # Ahead of the zero-factor rule: the product of two known factors is the ordinary fold's to name or to
            # decline, and `inf*0` names no number where an unknown factor by zero would have left the addend.
            return builder.operation(FloatAdd(), [c, builder.operation(FloatMul(), [a, b])])
        if 0.0 in (float_of(a), float_of(b)):
            return c
        if float_of(c) == 0.0:
            return scale_or_multiply(builder, a, b)
        fused = fused_scaling(hir, vid, lambda operand: float_of(remap[operand]))
        if fused is None:
            return builder.operation(FloatFma(), [a, b, c])
        base, scale, rendering = fused.base, fused.scaling, fused.rendering
        # Onto the scalings under it, a layer another consumer keeps included, where one host float names the whole.
        inner = read_scaling(hir, base, lambda operand: float_of(remap[operand]))
        if inner is not None:
            composed = scale.compose(inner.scaling)
            named = composed.rendering()
            if named is not None:
                base, scale, rendering = inner.base, composed, named
        # Addend first throughout, the order the machine without the operator states the sum in, so that both arrive
        # at the same nodes.
        match rendering.magnitude:
            case Identity() | Exponent():
                # An exact product has no rounding for the fusion to spare, so this is the sum of the two.
                return reduce_algebra(builder, FloatAdd(), [c, emit_rendering(builder, remap[base], rendering)])
            case Product(magnitude=magnitude):
                factored = factor_common_scale(builder, remap, scaling(remap, old_c), (base, scale))
                if factored is not None:
                    return factored
                factor = make_neg(builder, remap[base]) if rendering.negative else remap[base]
                return builder.operation(FloatFma(), [factor, emit_float_const(builder, magnitude), c])

    def reduce_hypot(builder: HirBuilder, legs: list[ValueId]) -> ValueId:
        """
        Exact for every value, the infinities included. Reached only where some leg is unknown, an all-known
        magnitude having been folded above, so a survivor always remains.
        """
        survivors = [leg for leg in legs if float_of(leg) != 0.0]
        assert survivors
        if len(survivors) == 1:
            return builder.operation(FloatAbs(), survivors)
        return builder.operation(FloatHypot(len(survivors)), survivors)

    def reduce_div(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if a == b:
            return emit_float_const(builder, 1.0)
        if float_of(a) == 0.0:
            return emit_float_const(builder, 0.0)  # `0/x == 0`: a numerator rule, so no operator algebra states it
        divisor = float_of(b)
        # A zero divisor is excluded because there is no reciprocal to multiply by at all. An infinite one is excluded
        # only because nothing has needed the fold; `1/inf` is `0.0`, a perfectly good second factor.
        if divisor is not None and divisor != 0.0 and math.isfinite(divisor):
            scaling = scaling_of(divisor)
            assert scaling is not None
            # A reciprocal that rails or falls into the host's subnormals renders as nothing: the division stands.
            reciprocal = (
                Scaling(1.0, -scaling.k, scaling.negative) if scaling.is_power_of_two else scaling_of(1.0 / divisor)
            )
            if reciprocal is not None and (rendering := reciprocal.rendering()) is not None:
                return emit_rendering(builder, a, rendering)
        return reduce_algebra(builder, FloatDiv(), [a, b])

    def reduce_iadd(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if opposites(a, b):
            return emit_int_const(builder, 0)
        return reduce_algebra(builder, IntAdd(), [a, b])

    def reduce_isub(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if a == b:
            return emit_int_const(builder, 0)
        if int_of(a) == 0:
            return make_ineg(builder, b)
        return reduce_algebra(builder, IntSub(), [a, b])

    def reduce_imul(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if int_of(a) == -1:
            return make_ineg(builder, b)
        if int_of(b) == -1:
            return make_ineg(builder, a)
        for const_side, other in ((b, a), (a, b)):
            scale = int_of(const_side)
            if scale is not None:
                k = _int_pow2_exponent(scale)
                if k:  # a zero exponent is `x*1`, left to the declared identity rather than minted as a scaling
                    return builder.operation(IntMulPow2(k), [other])
        return reduce_algebra(builder, IntMul(), [a, b])

    def reduce_idiv(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if a == b:
            return emit_int_const(builder, 1)
        if int_of(a) == 0:
            return emit_int_const(builder, 0)
        divisor = int_of(b)
        if divisor == -1:
            return make_ineg(builder, a)
        if divisor is not None:
            k = _int_pow2_exponent(divisor)
            if k:  # a zero exponent is `x // 1`, left to the declared identity rather than minted as a shift
                # The arithmetic right shift IS the floor division, exactly, negative dividends included.
                return builder.operation(IntShiftRight(), [a, emit_int_const(builder, k)])
        return reduce_algebra(builder, IntDivFloor(), [a, b])

    def reduce_imod(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if a == b or int_of(a) == 0:
            return emit_int_const(builder, 0)
        divisor = int_of(b)
        if divisor is not None:
            if abs(divisor) == 1:
                return emit_int_const(builder, 0)
            k = _int_pow2_exponent(divisor)
            if k is not None:
                # The floor remainder over a positive power of two IS the infinite two's-complement mask, negative
                # operands included, which is why the sign of the dividend never has to be asked.
                return builder.operation(IntBwAnd(), [a, emit_int_const(builder, divisor - 1)])
        return reduce_algebra(builder, IntMod(), [a, b])

    def reduce_ixor(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if a == b:
            return emit_int_const(builder, 0)
        if complements(a, b):
            return emit_int_const(builder, -1)
        if int_of(a) == -1:
            return make_ibwnot(builder, b)
        if int_of(b) == -1:
            return make_ibwnot(builder, a)  # `x ^ -1` is the complement at every width
        return reduce_algebra(builder, IntBwXor(), [a, b])

    def reduce_bxor(builder: HirBuilder, a: ValueId, b: ValueId) -> ValueId:
        if a == b:
            return emit_const(builder, BoolConst(False))
        if complements(a, b):
            return emit_const(builder, BoolConst(True))
        if bool_of(a) is True:
            return make_bnot(builder, b)
        if bool_of(b) is True:
            return make_bnot(builder, a)  # the 1-bit complement; MIR folds it into its consumer
        return reduce_algebra(builder, BoolXor(), [a, b])

    def emit_integral(builder: HirBuilder, operator: Operator, value: ValueId) -> ValueId:
        """Emit an operation whose result is an integer-valued float, so a rounding of it is later recognized free."""
        new_id = builder.operation(operator, [value])
        integral.add(new_id)
        return new_id

    def reduce_rounding(builder: HirBuilder, operator: Operator, value: ValueId) -> ValueId:
        return value if value in integral else emit_integral(builder, operator, value)

    def inner_operator(vid: ValueId) -> Operator | None:
        node = hir.nodes[vid]
        return node.operator if isinstance(node, Operation) else None

    def unsigned(vid: ValueId) -> ValueId:
        while isinstance(node := hir.nodes[vid], Operation) and isinstance(
            node.operator, (FloatNeg, FloatAbs, IntNeg, IntAbs)
        ):
            (vid,) = node.operands
        return vid

    def directional_infinity(test: ValueId, relation: ValueId) -> Operation | None:
        """
        `isinf(x) and x > 0` is `x == inf` for every x, and `isinf(x) and x < 0` is `x == -inf`; a sign chain over
        either `x` is the classifier's sideband. Taken only where it retires a member nothing else reads, since
        otherwise it adds a classifier to the conjunction it spares.
        """
        if uses[test] > 1 and uses[relation] > 1:
            return None
        match hir.nodes[test], hir.nodes[relation]:
            case Operation(operator=FloatIsInf(), operands=(x,)), Operation(
                operator=FloatComparison(relation=rel), operands=(y, zero)
            ) if hir.nodes[zero] == FloatConst(0.0) and unsigned(x) == unsigned(y):
                if rel in (Relation.GT, Relation.GE):
                    return Operation(FloatIsPosInf(), (y,))
                if rel in (Relation.LT, Relation.LE):
                    return Operation(FloatIsNegInf(), (y,))
        return None

    def bool_of(vid: ValueId) -> bool | None:
        const = known.get(vid)
        return const.value if isinstance(const, BoolConst) else None

    def reduce_bselect(builder: HirBuilder, cond: ValueId, a: ValueId, b: ValueId) -> ValueId:
        """
        Reduce `bselect(cond, a, b)` using its constant arms, which the universal mux identity in `build_value`
        has already made distinct; the NOTs fold consumer-side at MIR lowering. Every connective minted here goes
        through the declared algebra, because a constant arm often makes the gate it becomes a constant in turn -- a
        one-shot latch reduces to `first and False`, which is the latch's live-out written the long way.
        """
        assert a != b, "equal arms would read as the True/False entry below; the mux identity must have reduced them"
        a_const, b_const = bool_of(a), bool_of(b)
        if b == cond:
            return reduce_algebra(builder, BoolAnd(), [cond, a])  # (c, a, c) == c and a: Python's eager `and` shape
        if a == cond:
            return reduce_algebra(builder, BoolOr(), [cond, b])  # (c, c, b) == c or b: Python's eager `or` shape
        if a_const is not None and b_const is not None:  # both constant and distinct -> True/False or False/True
            return cond if a_const else make_bnot(builder, cond)
        if a_const is True:
            return reduce_algebra(builder, BoolOr(), [cond, b])  # (c, True, b) == c or b
        if a_const is False:
            not_cond = make_bnot(builder, cond)
            return reduce_algebra(builder, BoolAnd(), [not_cond, b])  # (c, False, b) == ~c and b
        if b_const is True:
            not_cond = make_bnot(builder, cond)
            return reduce_algebra(builder, BoolOr(), [not_cond, a])  # (c, a, True) == ~c or a
        if b_const is False:
            return reduce_algebra(builder, BoolAnd(), [cond, a])  # (c, a, False) == c and a
        return builder.operation(BoolSelect(), [cond, a, b])  # both arms dynamic: keep the mux

    def build_value(builder: HirBuilder, vid: ValueId, node: Node, remap: dict[ValueId, ValueId]) -> ValueId:
        if isinstance(node, Operation):
            # Ask what the operation names, but only where every operand is known -- and then no identity applies,
            # because an identity speaks for exactly the operand the compiler cannot see.
            consts = [const for operand in node.operands if (const := known.get(remap[operand])) is not None]
            if len(consts) == len(node.operands):
                try:
                    folded = node.operator.evaluate(consts)
                except NoNumber:
                    # The operation names no number, so it is copied verbatim and no rewrite below is offered it: with
                    # every operand in view there is nothing left for an identity to speak for, and `inf*0` is not
                    # the absorbing zero. Whether this costs the build is settled by the refusal gate, once every
                    # deletion has had its turn.
                    return copy_node(builder, node, remap)
                return emit_const(builder, folded)
        match node:
            case StateRead(slot=slot) if slot in unwritten:
                return emit_const(builder, unwritten[slot])
            case Const():
                return emit_const(builder, node)
            case Operation(operator=mux, operands=(cond, a, b)) if (
                isinstance(mux, _MUX) and bool_of(remap[cond]) is not None
            ):
                # A known selector picks an arm and the other becomes irrelevant, so neither is evaluated here. What
                # the unselected one names is settled where it is folded, not by the mux that never selects it.
                return remap[a] if bool_of(remap[cond]) else remap[b]
            case Operation(operator=mux, operands=(_cond, a, b)) if isinstance(mux, _MUX) and remap[a] == remap[b]:
                # The selector cannot matter once both arms name one value -- the shape an if-converted diamond leaves
                # once its spliced arms are interned into one block. Reducing it here is also what keeps the
                # constant-arm rules below reachable only for arms that DIFFER.
                return remap[a]
            case Operation(operator=IntToFloat(), operands=(a,)) if isinstance(inner := inner_operator(a), FloatToInt):
                # float(int(x)) is the rounding the conversion performs
                return reduce_rounding(builder, FloatRounding(inner.rounding), remap[_sole_operand(hir.nodes[a])])
            case Operation(operator=FloatToInt(), operands=(a,)) if isinstance(inner_operator(a), IntToFloat):
                return remap[_sole_operand(hir.nodes[a])]  # int(float(i))
            case Operation(operator=FloatToInt(), operands=(a,)) if isinstance(
                inner := inner_operator(a), FloatRounding
            ):
                # Whatever mode the conversion has, the value it reads is integral: it converts in the rounding's.
                return builder.operation(FloatToInt(inner.rounding), [remap[_sole_operand(hir.nodes[a])]])
            case Operation(operator=FloatNeg(), operands=(a,)):
                return make_neg(builder, remap[a])
            case Operation(operator=FloatAbs() | IntAbs() as magnitude, operands=(a,)):
                return builder.operation(magnitude, [remap[unsigned(a)]])
            case Operation(operator=FloatAdd(), operands=(a, b)):
                return reduce_add(builder, remap, a, b)
            case Operation(operator=FloatMul(), operands=(a, b)):
                return reduce_mul(builder, remap, vid, a, b)
            case Operation(operator=FloatMulPow2(k=k), operands=(a,)):
                return reduce_mul_pow2(builder, remap, vid, a, k)
            case Operation(operator=FloatDiv(), operands=(a, b)):
                return reduce_div(builder, remap[a], remap[b])
            case Operation(operator=FloatFma(), operands=(a, b, c)):
                return reduce_fma(builder, remap, vid, a, b, c)
            case Operation(operator=FloatHypot(), operands=legs):
                return reduce_hypot(builder, [remap[leg] for leg in legs])
            case Operation(operator=FloatRounding() as op, operands=(a,)):
                return reduce_rounding(builder, op, remap[a])
            case Operation(operator=IntToFloat(), operands=(a,)):
                return emit_integral(builder, IntToFloat(), remap[a])
            case Operation(operator=IntNeg(), operands=(a,)):
                return make_ineg(builder, remap[a])
            case Operation(operator=IntBwNot(), operands=(a,)):
                return make_ibwnot(builder, remap[a])
            case Operation(operator=BoolNot(), operands=(a,)):
                return make_bnot(builder, remap[a])
            case Operation(operator=IntAdd(), operands=(a, b)):
                return reduce_iadd(builder, remap[a], remap[b])
            case Operation(operator=IntSub(), operands=(a, b)):
                return reduce_isub(builder, remap[a], remap[b])
            case Operation(operator=IntMul(), operands=(a, b)):
                return reduce_imul(builder, remap[a], remap[b])
            case Operation(operator=IntDivFloor(), operands=(a, b)):
                return reduce_idiv(builder, remap[a], remap[b])
            case Operation(operator=IntMod(), operands=(a, b)):
                return reduce_imod(builder, remap[a], remap[b])
            case Operation(operator=IntBwXor(), operands=(a, b)):
                return reduce_ixor(builder, remap[a], remap[b])
            case Operation(operator=BoolXor(), operands=(a, b)):
                return reduce_bxor(builder, remap[a], remap[b])
            case Operation(operator=BoolAnd(), operands=(a, b)) if (
                classifier := directional_infinity(a, b) or directional_infinity(b, a)
            ) is not None:
                (operand,) = classifier.operands
                return builder.operation(classifier.operator, [remap[operand]])
            case Operation(
                operator=BoolAnd() | BoolOr() | IntBwAnd() | IntBwOr() as gate, operands=(a, b)
            ) if complements(remap[a], remap[b]):
                assert gate.absorbing is not None
                return emit_const(builder, gate.absorbing)  # `c and not c`, `i | ~i`
            case Operation(operator=IntComparison() | FloatComparison() as relation, operands=(a, b)) if (
                remap[a] == remap[b]
            ):
                # Reflexive over every value -- the charter admits no NaN to except -- so the relation's answer over
                # one value is its answer over any.
                return emit_const(builder, BoolConst(relation.relation.holds(0, 0)))
            case Operation(operator=BoolSelect(), operands=(cond, a, b)):
                return reduce_bselect(builder, remap[cond], remap[a], remap[b])
            case Operation(operator=operator, operands=operands):
                return reduce_algebra(builder, operator, [remap[o] for o in operands])
            case _:
                return copy_node(builder, node, remap)

    return rebuild(hir, build_value)
