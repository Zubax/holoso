# Holoso design

>*Perfection is achieved not when there is nothing more to add, but when there is nothing left to take away.*

Holoso translates a small subset of Python into synthesizable Verilog that does not depend on any FPGA vendor. The
subset is aimed at numerical control and digital signal processing kernels. See `README.md` for the scope and
`PRIOR_ART.md` for why existing tools do not fit.

THIS IS NOT A SPECIFICATION. This document describes the architecture we are building toward, and it records what the
code itself cannot tell a reader: why each decision was made, which alternatives were tried and rejected (with their
measurements), worked examples, ideas we have deferred together with the mechanism we would use for each, the places
where we deliberately depart from Python and from IEEE 754, and a glossary of the project's terms. It does not explain
how a particular pass, operator or routine does its job; the code is the place for that. Many of the trade-offs below
will not survive contact with reality, and we redesign freely when they don't. Keep exact code references and the
mechanics of the test suite out of this document. The examples under `examples/` show what the compiler is for.

## Direction

We build our own compiler. The work that sets Holoso apart happens in the front and middle of the compiler: partial
evaluation of Python, inference of array shapes, and scheduling operations onto a small number of shared operators. No
existing high-level synthesis (HLS) tool does this for Python, and most of them would impose a pipeline-oriented
optimizer that we do not want. We use lightweight Python tools only where they clearly pay for themselves.

The output is a specialized program rather than a pipeline. Holoso synthesizes a sequential finite-state machine (FSM),
which we call a zero-instruction-set computer (ZISC). The machine time-multiplexes a few shared arithmetic operators
over a register file. A streaming pipeline can accept new inputs on nearly every cycle; Holoso does not aim for that.
Instead, a transaction, one call of the kernel, takes as long as the scheduled program takes. When the program has no
branches, that cost is an exact cycle count known at compile time, derived from the latency of each operator, and the
interval between transactions follows from it. This makes Holoso more of a compiler problem than a circuit-design
problem.

Compilation is deterministic. For fixed inputs and fixed versions of the dependencies, Holoso produces byte-identical
output (diagnostics and reports aside). This holds because every iteration whose order could vary is put in a fixed
order, and because every randomized optimization starts from a fixed seed. The version of Yosys that Holoso uses to
convert the operator modules into Verilog counts as one of these dependencies.

Holoso follows an "optimal or refuse" rule. For any configuration it either builds the best kernel that configuration
allows, with no wasted logic, no wasted cycles and no padding, or it raises an error that names the offending option and
explains why. Working around a configuration that does not fit, just so that something builds, is an anti-goal.

## Compiler structure

```mermaid
flowchart LR
    Python[Python] -->|front end| HIR[HIR]
    HIR -->|optimize / check / select| MIR[MIR]
    MIR -->|schedule / bind / allocate registers| LIR[LIR]

    LIR -->|backend| Verilog[Verilog]
    LIR -->|backend| Testbench[Testbench]
    LIR -->|backend| Report[Report]
    LIR -->|backend| Model[Model]
```

After the front end's own representation, the Eel (see Front end), the compiler passes a kernel through three
intermediate representations.

The high-level intermediate representation (HIR) describes what to compute. It is a control-flow graph (CFG) of basic
blocks with real branches, and inside each block the values are in static single assignment (SSA) form. HIR is
independent of the target and purely semantic: it does not know how any operation will be implemented.

The middle intermediate representation (MIR) describes which hardware will do the computing. Every operation in it is
bound to the hardware primitive that computes it (see the Glossary), a step called selection, but nothing is scheduled
yet. MIR is the first stage that may look at how the hardware operators are configured or at the numerical limits of the
operand formats.

The low-level intermediate representation (LIR) is the microprogram. It is the stream of operations after scheduling,
after binding to operator instances and after register allocation, over typed storage. Because these three decisions fix
when every operation runs and where its result goes, LIR also fixes the controller's timing and the order of the steps
in the program; a backend decides only how to encode the control word of each step (see the Glossary) and how to write
the machine out.

The backends produce Verilog, a testbench, an HTML report and a numerical model, and other hardware description
languages may follow later. The numerical model emulates the emitted Verilog exactly, bit for bit and cycle for cycle,
except for the error outputs. This lets us check every compiler stage down to LIR quickly, before entering the slow loop
of emitting and simulating Verilog.

## Glossary

Each entry relies only on the entries above it.

- Kernel: the Python function or bound method that Holoso synthesizes into one Verilog module. A transaction is one call
  of the kernel: the module accepts its inputs, computes, and presents its outputs.
- Partial evaluation: running the parts of a program whose inputs are known at compile time, which leaves the residual
  program, the part that depends on run-time inputs.
- Eel: the front end's own representation. All three stages of the front end work on it (see Front end), and it never
  reaches HIR.
- ZKF: Zubax Kulibin Float, the library of floating-point operators for FPGAs (with emulators) from which Holoso builds
  its float hardware.
- Operator block, operator and instance: an operator block is one configured hardware module, either a ZKF float
  operator or one of Holoso's own integer modules. A single operator block supplies the timing, the bit-exact reference
  arithmetic and the register-transfer-level (RTL) description, so these three cannot disagree. An operator is one kind
  of operator block as the user configured it, together with the number of physical copies of it that the machine may
  contain; each copy is an instance. The operator is the unit of resource sharing and owns the hardware, and the public
  options configure operators kind by kind. An HIR operator is a different, purely semantic notion: the kind of an HIR
  operation, which knows nothing about hardware. Elsewhere in this document, a block without qualification is a basic
  block of the control-flow graph.
- Operator names: each operator is named after its field in the public options. The integer operators are `iadds` (the
  integer adder, which also subtracts and compares), `imuls` (the integer multiplier), `idivs` (the integer divider),
  `iabss` (absolute value), `ishft` (the shifter) and `ipopcnt` (population count). The float operators are `fadd`,
  `fmul`, `ffma` (fused multiply-add), `fdivsqrt` (division and square root by one digit-recurrence pipeline), `fcmp`
  (the comparator: comparisons, minimum and maximum), `frint` (the rounder, also to an integer), `ffromint` (conversion
  from an integer), `filog2` (the exponent extractor, giving the binary exponent of a float as an integer), `fmul_ilog2`
  (multiplication by a power of two given by its integer exponent, also called the scaler), `fexp2`, `flog2`, and
  `fcordic`. The last is the CORDIC (coordinate rotation digital computer), which either rotates a vector to compute the
  sine and the cosine of an angle or vectors it, that is, turns it onto the axis, to compute atan2 and the magnitude,
  the square root of a sum of squares as in `math.hypot`.
- Immediate: an input of an operator block other than its operands, its clock and reset, and its handshake signals, such
  as the `sub` input of the integer adder or the `round_mode` input of the rounder. Its value selects which operation
  the operator block performs. On some operators, today only the CORDIC, it also selects the timing. Constant data
  values are operands, not immediates. An operator may have any number of immediates of any shape; the fact that today's
  operators have at most one, of one bit or of an enumerated type, is a coincidence and not a requirement.
- Drive: an operator together with a value for each of its immediates. A drive is one way of activating the operator
  block.
- Primitive: what an operation computes, described by a signature with one result, a bit-exact reference semantics and,
  for an inline primitive, a way to render it in Verilog. A pooled primitive runs on an operator; it is one output of
  one drive, and it shares that operator in time with every other primitive that runs on it. Addition, the sine and the
  comparison `a < b` are pooled primitives. An inline primitive needs no operator: it is combinational logic emitted as
  a single expression, such as boolean logic, a select or a conversion to or from a boolean. A MIR operation is one use
  of a primitive.
- Mirror: the primitive (or, in HIR, the operator) that produces the same value when its first two operands are swapped.
  A commutative primitive is its own mirror, and `a > b` is the mirror of `a < b`. A difference has no mirror. A minimum
  or a maximum of two floats is its own mirror in HIR, where either operand may answer a tie (see the Fastmath charter),
  but has none as a primitive, whose results are exact to the bit.
- Error output: an output of an operator block that flags a failure caused by the input data, such as a division by zero
  or an argument outside a function's domain.
- Step: one word of the microcode. A microcode word is a pre-decoded control word that drives every operator and every
  register for one clock cycle. The program counter (PC) holds the address of a step, and a microcode field is a slice
  of the word.
- Fetch lag: the microcode is read through a short pipeline, and the fetch lag is how many steps that pipeline runs
  ahead of the step being executed; it is two.
- Read-first: within one clock cycle, a register read returns the old value, before any write in the same cycle takes
  effect. This is why a consumer must wait one extra cycle after its producer.
- Issue, commit and landing: the three moments in the life of a result, each counted by the step that the PC addresses.
  A step's control word reaches the datapath one fetch lag after the PC addresses it. An operation issues on the step
  whose control word starts it, and its operator samples the operands one fetch lag later. It commits on the step whose
  control word writes its result, which is the issue step plus the operation's latency. The result lands, meaning that a
  read first sees it, one fetch lag plus one read-first cycle after the commit. A consumer therefore issues no earlier
  than the step after its producer commits.
- Conditioner: a transformation decided at compile time and folded into the port that reads a value, or into the
  register write that stores it, at no operator cost. A float carries a sign control (negate, take the absolute value,
  or both), which float operand ports apply. A boolean carries an inversion. An integer carries nothing, because
  negating a two's-complement number is not free in hardware.
- Firing: one issue of an inline primitive or of one drive. When several operations in the same basic block use the same
  drive, read the same operands in the same order and apply the same conditioners, one issue computes all of them, and
  they form a single firing. Each member of a firing lands its output port in a register of its own.
- Unconditioned operand: an operand of a primitive that never looks at the operand's sign bit, such as the exponent
  extractor and the tests for finiteness and for zero. Such an operand accepts only the identity conditioner. A sign
  transformation in front of it is dropped instead of folded, because otherwise a transformation that no result can
  observe would cost a second firing for the same answer.
- Specialization: building an instance's operator block with every immediate fixed to the value that all the primitives
  bound to the instance agree on (and, for the CORDIC, leaving out the logic that computes the magnitude when nothing
  reads the magnitude). The specialized operator block then drops the inputs and the logic that those fixed values make
  unnecessary, and it keeps the timing of every drive it still runs.
- Frame: the sequence of steps that one basic block occupies, from its entry to its terminator, the jump, branch or
  return that ends it. The length of the frame is the block's PC span.
- Drain: the cycles a block's terminator waits after the block's last commit, so that the results still landing in its
  frame can arrive.
- Spill: not a spill to memory, but a result whose landing falls after its block's terminator, inside the frame of a
  later block reached through successors that each have a single predecessor. Spills are how work overlaps across block
  boundaries.
- Bank: one of the two register files. Each register of the wide data bank holds a whole integer or a whole float; the
  boolean bank holds single bits.
- Slot (state slot): a register that holds persistent state from one transaction to the next, such as `self.x`. Its
  live-in is the value it holds when a transaction begins, and its live-out is the value it must hold when the
  transaction ends.
- Phi: in SSA form, the value at a point where control flow merges, which takes the value of whichever predecessor
  control arrived from; the value from each predecessor is an arm of the phi.
- Coalesce: assign a phi and the values that flow into it to one register, so that no copy is needed to merge them.
- Install: a copy that writes a value into a slot or into the register of a phi, needed when the value could not be
  written there directly.
- Mux arm (multiplexer arm): one input of a register-file multiplexer. It is either one of the sources that an operand
  port's read multiplexer chooses from, or one of the writers that a register's write selector chooses from. The
  steering is the multiplexer logic that the register allocator minimizes on the read ports and the wide registers. It
  counts the arms beyond the first of each port and of each register, because a single source needs no multiplexer.
- Orientation: when every primitive in a firing has a mirror, the firing can take its two operands in either order. The
  orientation is the order chosen. Swapping costs no hardware, but it moves each operand from one port's read
  multiplexer to the other's.
- Register price: how many mux arms one register is worth to the register allocator.
- Handshake: the ready/valid signal pairs at each end of a transaction. When `in_valid` and `in_ready` are both high,
  the module accepts its inputs; this is the accept edge. When `out_valid` and `out_ready` are both high, it releases
  its outputs; this is the release edge. A handshake-gated write is a register write chosen by one of these edges rather
  than by the microcode, such as loading an input at the accept edge or installing a slot at the release edge. A
  register has at most one such write.
- Dwell: the PC staying at one of the two places where the machine waits: step 0, where it waits for the accept, and the
  exit step that ends a transaction, where it waits for the release.
- Transaction latency: the exact number of cycles that the executed path takes, from the cycle in which the inputs are
  accepted to the first cycle in which `out_valid` is high.
- Initiation interval (II): the number of cycles between two consecutive accepts when `in_valid` and `out_ready` are
  held high. The release returns the PC to step 0, which accepts the next transaction one step later, so the II equals
  the transaction latency plus one. The two are reported separately because that relation is a property of the
  controller, not of the API.
- ZISC: zero-instruction-set computer, the microcode-driven sequential machine Holoso synthesizes. Each of its steps is
  a very long instruction word (VLIW) that drives every operator and every register at once.

## Fastmath charter

We depart from IEEE 754 wherever that makes sense for numerical control and signal processing. For example, Holoso has
no NaN and no subnormal numbers, and the sign of a zero carries no meaning: folding and the algebraic identities may
give a zero of either sign where IEEE 754 prescribes one. For the same reason, the minimum or the maximum of two
operands that compare equal may be either of them, whatever the order in which the source names them.

The optimizer does not model the hardware. This rule is the easiest one to break, because breaking it looks like
diligence. Constant folding and constant evaluation use the compiler's own arithmetic, with integers of unlimited range
and floats at the precision of the host, and never the target's number format. A folded result may therefore differ from
what the hardware would compute for the same expression, and that is intended. Never add a check that refuses a rewrite
because the hardware would answer differently, and never consult a number format to decide whether a rewrite is allowed.
This rule binds the optimizer's own passes. It does not bind MIR, the layer that knows the machine, which may feed facts
about the machine back into the graph and run the optimizer again (see MIR).

The optimizer relies on algebraic identities wherever it cannot see the values involved. These identities hold for every
possible value of an unknown operand, and the absence of NaN makes many of them possible:

- commutativity, associativity and distributivity;
- `x/x == 1`, even for `x = 0`;
- `x/y == x*(1/y)`;
- `1/(x*y) == (1/x)*(1/y)`, although the two sides differ at `x = 0, y = inf`, where the left side is an infinity and
  the right side is zero;
- `x*0 == 0`, even when `x` is not finite;
- `0/x == 0`, `x+(-x) == 0` and `(-x)*y == -(x*y)`;
- `int(float(i)) == i`, even where the float cannot hold every bit of `i`, and `float(int(f)) == trunc(f)`;
- a float sum may be treated as a linear combination: a constant factor may be distributed across its terms (and then
  rounded), and terms that add up to zero cancel.

The list can grow, as long as each new identity follows the same principles.

The last identity reaches further than the others. The optimizer detects cancellation from the terms alone and never
from the reason they were written. As a result, Kahan summation, TwoSum and Dekker splitting, the classic algorithms
that recover the rounding error of a sum or a product, reduce to the plain arithmetic they were meant to compensate. The
rewrite also rounds the coefficient it produces, once, which improves accuracy where the written difference cancels and
can worsen it where it does not. Two examples:

- `3x+3y` becomes `3(x+y)`, which rounds twice instead of three times. In the e6m18 format (6 exponent bits and an
  18-bit significand), for `x=0.1, y=0.7` the written form gives 2.4000091552734375 and the rewritten form
  2.399993896484375; for `x=7.7, y=0.3` they give 24.0001220703125 and 24.0.
- `x - 0.999x` becomes `fl(0.001)·x`, where `fl(0.001)` is 0.001 rounded to the format. The written difference loses
  significant digits to cancellation, while the rewritten form loses none. Over 2000 values of `x` in \[0.5, 4\] in the
  e8m36 format (8 exponent bits and a 36-bit significand), the root-mean-square relative error, in units of the format's
  machine epsilon (2^-35), is 243 for the written form and 0.265 for the rewritten one.

The optimizer may remove or reorder operations that can raise errors. An operation it removes raises no error, and an
operation it moves raises its error at its new place. Bit-exact agreement with the program as written, agreement with
Python on the host, and conformance to IEEE 754 are all anti-goals. A test that checks the hardware's answer for an
expression the optimizer can fold is wrong by definition.

When every operand is known, no identity is involved and ordinary arithmetic decides. Each operator answers the way its
registered reference implementation does, which for some functions is numpy's behavior rather than that of the `math`
module: `log2(0.0)` folds to `-inf`, as the hardware computes, where `math.log2` would raise, and `np.floor(inf)` folds
to infinity, where `math.floor(inf)`, which returns an integer, would raise. When the reference raises an exception or
would produce NaN, there is no value, and the build is refused, as with `math.sqrt(-1.0)`, `inf - inf` or `1 << -1`, if
the expression survives optimization (see below). When the reference returns a value, the fold uses it, infinities
included. Python is not consistent about which cases raise and which return a value, and neither is Holoso, because
imposing a consistency the language lacks would mean inventing answers. Nothing else stops a fold: neither the size of
the result nor whether the target format can represent it.

A constant that the machine must actually hold is a different matter. A float whose encoding would turn a finite nonzero
value into zero or infinity, or an integer outside the signed range of the machine word, is refused when the hardware is
selected, instead of silently becoming whatever it encodes to (except a constant factor of a product; see MIR). Only
constants that become stored words are checked. The power-of-two factor of a float scaling never becomes a float word:
only its exponent is stored, as an integer saturated to the word, so it is never refused.

Constants are folded in two places. Both use the same evaluation, but they fold different forms of an expression, so
their answers can differ. The front end folds an expression whose operands are all known, exactly as the source writes
it. A value that becomes constant only through optimization is folded later, on the graph that MIR has restated for the
target (see MIR). With `A = 1+2**-30` and `B = 1-2**-30`, a literal `math.fma(A, B, -1.0)` folds to -2^-60 whether or
not the machine has `ffma`. The same fused multiply-add, with operands that only the optimizer discovers, folds to 0.0
on a machine without the `ffma` operator, because that machine computes it as a product followed by a sum. Similarly,
`sin(x - x + 1e15)` folds through the conversion of the angle to turns (fractions of a full circle; see MIR) and gives
0.83147, while Python's `sin(1e15)` is 0.85827.

The identities and the arithmetic on known values deliberately diverge. `x/x` is rewritten to `1`, so the hardware
answers 1 even when `x` is zero at run time, while `0.0/0.0` written out in the source is refused at compile time.

The error outputs report failures that depend on the input data. An expression that cannot produce a number at all is a
defect in the program and is refused, but only if it survives optimization. Unrolling and inlining substitute values, so
the compiler can itself create such expressions. In `for w in [4.0, -1.0]: r = r or (w > 0.0 and x < math.sqrt(w))`, the
second trip computes `math.sqrt(-1.0)`, because `and` evaluates both of its operands, even though the false `w > 0.0`
then discards the result. Refusing such an expression would hold the program responsible for the compiler's own
transformation. Refusal is therefore based on what survives. When the compiler tries to fold an operation that cannot
produce a number, the fold fails without a diagnostic and leaves the operation as written. A single check at the
boundary between HIR and MIR then refuses whatever such operations remain. Anything that no identity erased, that no
guard excluded and that is still live belongs to the program. Because such an operation has no value the compiler can
name, every identity treats it as an unknown: `x/x` is 1 even when `x` is `inf - inf`.

This makes refusal a license, not a promise. The compiler may refuse an expression that fails on every run, but it does
not promise to find every such expression, so two spellings of the same kernel can behave differently: one is refused
and the other builds. The only cost is the missing diagnostic. The kernel that builds answers whatever its hardware
computes and raises the error output where the failing operator has one. For example, `return x // 0` with an input `x`
builds a divider that flags an error on every transaction. A missed refusal is never a defect; a wrong answer always is.

## Python API

The main entry point is `synthesize`. It returns its result in memory and writes no output files unless asked to. The
user passes the live Python object rather than a source file. This is more convenient, and it is also strictly more
capable, because the live object carries the run-time environment that the front end needs in order to tell compile-time
values from run-time ones: its `__globals__`, its closure, and the state left by running `__init__`. That environment is
what lets the compiler evaluate tables computed at import time and follow and inline the callables the kernel imports.
The object passed in is the root of compilation. What the compiler ignores is not listed by hand; it follows from what
is reachable from the root and from which values are known at compile time.

Besides the generated RTL, the testbench, the numerical model and the report, the result contains the canonical text of
the Eel: the root function after desugaring, and the whole residual program, with every callee inlined, after partial
evaluation. The Eel does not survive into HIR, so this text is the only way to review a decision of the front end after
the fact. It lets the compiler explain itself next to what it produced.

A plain function becomes a stateless module. To get a stateful module, the user passes a bound method of an already
constructed instance, as in `synthesize(filt.update, options)`. The values of the instance's attributes at that moment
become the reset state, and the method becomes the body that the compiler analyzes. The constructor runs as ordinary
Python, so its arguments are fixed into the build. An instance whose class defines `__call__` is compiled through that
method, just as calling the instance would invoke it, even when `__call__` is a static or class method. In other words,
the compilation target is resolved exactly as a callee inside a kernel would be. The live-out of a state slot costs a
register only if a later transaction reads the slot, so an attribute that nothing reads holds no state. A public
attribute, one whose path contains no name starting with an underscore, is also an output of the module, so it keeps its
port and the computation that feeds it. A private attribute that nothing reads costs nothing at all. A slot that no path
writes holds its reset value forever, which the front end cannot always see: the only write may sit in a branch that the
optimizer later proves never runs. Every read of such a slot is therefore its reset value, so it costs no register, and
a public one keeps its port, driven by that constant. If every return site returns the value of the same public
attribute, the return value shares that attribute's port.

## Types

Values at run time have one of three types.

- `float`: a single ZKF format per build, with WEXP exponent bits and a WMAN-bit significand that includes the implicit
  leading one, so e6m18 is 24 bits wide with the sign. Formats that suit FPGAs usually make WMAN a multiple of the
  operand width of the FPGA's digital signal processing (DSP) multiplier tiles, which is commonly 18 bits. For example,
  WEXP=8 and WMAN=36 give good precision, while WEXP=6 and WMAN=18 suit smaller targets.
- `bool`: a single bit.
- `int`: an integer in the mathematical sense, without a width, throughout the front end and HIR, although MIR tells the
  optimizer the word width (see MIR). It receives its hardware width in MIR and below. An expression that mixes integers
  and floats is promoted to float, as in C.

The float format and the integer format travel side by side through MIR into LIR. The user configures only the float
format and a lower bound on the integer width, `wint_min`. If any float survives optimization, the machine word is the
wider of the two, so that a float fits in every register. The word width does not merely follow from the graph; the
optimizer uses it, so it changes the graph: for example, a left shift of a run-time value by a constant count of at
least the word width folds to zero, and that fold can enable further folds. The graph is therefore derived first with
the widest word the configuration allows. If no float survives in that graph, the word only needs to be `wint_min` bits
wide, so the graph is derived again with that narrower word. The narrower word is adopted if the re-derived graph passes
the check for operations that produce no number and still holds no float; otherwise the wider word stays. Once adopted,
the narrower word is final: a constant it cannot hold is refused, as on any machine with that word, because `wint_min`
is the user's own limit. A change of word width can erase work as well as revive it, so a fixed point need not exist,
and the narrowing is attempted once rather than iterated.

Integers are signed two's complement, and they saturate at the extremes of their range instead of wrapping around.
Saturation is defined behavior, the counterpart of a float overflowing to infinity, so it does not raise an error flag.
If it did, a saturating operation in an arm that if-conversion (see HIR) has turned into straight-line code would raise
an error even when that arm's branch was not taken. The left shift `<<` is a deliberate exception: it is a raw bit shift
that truncates at the word width. On a 16-bit word with `x = 5000`, `x << 3` wraps around while `x * 8` saturates, and
for this reason a multiplication by a power of two is built as a multiplication, never as a shift. (Written with literal
operands, both expressions fold to 40000, and a 16-bit machine refuses that constant.) A negative shift count at run
time shifts in the opposite direction, where Python would raise an exception; a negative count known at compile time is
refused. There are no modular or unsigned integer types, so an accumulator that should wrap around needs an explicit
mask. The mask cannot rescue the addition it guards, because saturation happens first, so the word must hold the
unmasked sum, and every wide register pays for that width.

A wide register holds a whole value of either kind: an integer fills it exactly, and a float occupies its low bits. The
register files are split only by the width of the scalar, so the wide bank is neutral storage rather than float storage,
and floats and integers share it without either being privileged. Where `wint_min` exceeds the width of the float,
floats may pay for this with unused flip-flops and slightly wider read multiplexers, unless synthesis removes the dead
bits, as Yosys and Vivado do. A kernel that needs no wide integers avoids the cost by configuring a low `wint_min`. A
single representation without special cases is worth more than the bits it wastes.

The front end resolves array shapes and the structure of aggregates at compile time, and none of it reaches HIR.
Integers computed at run time, by contrast, travel through the whole pipeline into every backend.

## Operators

Once hardware is selected, Holoso keeps two things apart: what a firing computes, which is its primitive, and what it
runs on, which is its operator. A pooled primitive takes its signature and its timing from its operator block, and its
reference arithmetic is that operator block's own evaluation. (An inline primitive has no operator and carries its own.)
As a result, the timing the scheduler relies on, the arithmetic the numerical model computes and the RTL the backend
instantiates all come from one source and cannot drift apart. This is what lets one operator serve several primitives,
each with a latency of its own that is still known at compile time. Each primitive takes its timing and operand ports
from the operator block that an instance would get if it ran only that primitive, and since all primitives of one drive
fix the immediates to the same values, they get the same timing and the same ports. Nothing enumerates the combinations
of immediate values, so an operator may have any number of immediates, and a combination that no primitive uses does not
even have to be buildable. In this way one CORDIC serves the sine, the cosine, atan2 and a fused magnitude; one
digit-recurrence pipeline serves the quotient and the square root; one integer adder serves sums, differences and
comparisons; and one float comparator serves the relations, the minimum and the maximum. A kernel whose operations
compete for one operator asks for more instances of it.

A single drive produces several results at once. A rotation produces both the sine and the cosine, and a vectoring
produces both the angle and the magnitude. An integer subtraction produces the difference together with flags that tell
how its operands compare, and the comparator produces its flags together with the minimum and the maximum. Therefore,
when several operations in one basic block use the same drive and read the same operands, in the same order and with the
same conditioners, they become a single firing when LIR is built, regardless of how lowering produced them. The order of
the operands matters here, so operations that read one pair in opposite orders are brought to a common order first. HIR
interns an operation together with its mirror, which makes `a + b` and `b + a`, or `a < b` and `b > a`, a single value,
and likewise two fused multiply-adds that differ only in the order of their factors, or two magnitudes whose first two
legs are swapped. Different results of one pair are left to MIR: once selection has settled what each port reads, it
exchanges the operands of an operation to let it join the firing of another, provided the operation has a mirror or is a
float minimum or maximum. A difference keeps the order in which it was written, and the comparisons of the same pair
follow it. The following results therefore cost no hardware of their own. The relations, the minimum and the maximum of
one pair of float operands share one comparator firing. The relations between two integers that are also subtracted come
from the subtraction. A rounding and the integer conversion of the same rounding share one firing of the rounder, and
the quotient and the remainder share one firing of the divider. Chains of negations and inversions fold into the
conditioners of the operations that read them.

A primitive also has an initiation interval of its own, distinct from the machine's, which the Glossary defines: the
number of cycles after a firing before its instance can accept the next one. It exceeds the primitive's latency by at
most one, which keeps the window in which an instance is busy from outlasting the basic block that issued the firing
(see Control flow). A latency may be zero: an operator without register stages is combinational, and its firing reads
its operands and commits its result in the same step, just as an inline primitive does. Results leave an instance in the
order in which they were issued, so the busy window is the only constraint that applies to each instance. An operator
block with a single timing guarantees this order by construction. An operator whose drives have different timings, such
as the CORDIC, which rotates and vectors with different latencies, holds at most one firing per instance at a time,
whichever drive issued it: each such drive has an initiation interval at least as long as its latency, which the
compiler checks. This requirement applies only to the drives a kernel uses: if an operator's unused drives would
overlap, that does not concern a kernel that never issues them. An operator with several timings and overlapping firings
falls outside this model and would need a rule of its own. Whatever timings an operator block offers, each primitive has
exactly one, that of its drive, and the compiler schedules, checks and models a firing by that timing alone.

Hardware selected by an immediate that no bound primitive uses, and the CORDIC's magnitude logic when nothing reads the
magnitude, is removed by construction; any other output that nothing reads is left unconnected for synthesis to prune.
Which primitives an instance runs is settled only when register allocation binds them, so that is when each instance's
operator block is specialized. A CORDIC that only rotates drops the vectoring datapath, and a divider that only divides
drops the square-root datapath. A rounder that performs a single kind of rounding, an adder that only adds or only
subtracts, and a shifter that shifts in only one direction fix that immediate inside the module. An immediate to which
the instance's primitives assign different values stays an input of the operator block and is driven by a microcode
field on every firing. A specialized operator block keeps every remaining port at its unspecialized shape, because the
microcode encodes a kept immediate by that shape and the backend connects every error output of every instance. ZKF
guarantees that a drive keeps its timing and its arithmetic in every build that contains it, so the schedule never
depends on specialization. The numerical model evaluates each firing on the operator block that its instance actually
renders, so a specialization that computed something different would show up as a disagreement with an interpreter of
the unscheduled MIR (see Numerical model, testbenches and report).

Each kind of operator, float or integer, corresponds to exactly one field of the public options, and that field holds
the operator's own settings. An operator is built from the machine's number formats, and only if the kernel uses it. A
configured operator that the kernel never reaches therefore costs nothing, and a build whose format lies outside an
operator's supported range is refused only if it actually needs that operator. Every float operator is optional, which
makes its presence a semantic choice as well as a choice about area. With `ffma`, a fused multiply-add written in the
source is rounded once, unless the optimizer reduces it to a plain product or sum (see HIR optimization); without it,
the machine rounds the product and the sum separately. Likewise, a magnitude that is not fused into an atan2 (see MIR),
with two or more terms that survive simplification, including the Euclidean norms, needs `fdivsqrt`, `filog2` and
`fmul_ilog2` in addition to the operators that compute its squares and sums. A kernel that cannot be computed with the
operators it was given is refused when MIR is lowered. An operator that serves several operations is configured as one
unit, so division comes together with the square root, rounding with the conversion from float to integer, and the
relations with the minimum and the maximum. Integer operators are never optional, only tunable: the integer vocabulary
is so small that a kernel using integers needs nearly all of it. Holoso checks only its own settings, such as the
instance count; whether an operator block accepts the rest of its configuration is up to that operator block, whose own
exception propagates to the user.

## Front end

The front end consists of three stages that share one representation, the Eel: desugaring, partial evaluation and HIR
emission. Their responsibilities do not overlap, so that special cases have nowhere to accumulate. All of Python's
syntactic variety is absorbed in one place, every semantic decision has exactly one owner, and a construct that cannot
be desugared into the Eel's vocabulary is handled by extending that vocabulary, not by patching later stages. The Eel
has a canonical printed form, so one can inspect what desugaring and partial evaluation did.

Desugaring deals only with syntax: which names bind where, the order of evaluation, and the reduction of each construct
to a single spelling. It knows nothing about types and evaluates nothing. Everything is rejected by default, and only an
explicit list of source constructs is accepted; dead code gets no exemption. `pass` and a statement that is only a
literal, such as a docstring or `...`, are accepted and do nothing, and an `assert` is accepted without its body being
checked and is then ignored entirely, as Python does under `-O`. Name resolution reproduces exactly how CPython
classifies each name statically, because the kernel must mean the same thing it means when the host runs it. A function
is identified with the code object it holds: its source is the text from which that code object was compiled, regardless
of where the function's name or a decorator's `__wrapped__` attribute points, so a wrapper is compiled as the wrapper.
The source text is read at synthesis time and used as it stands, so an edit made between import and synthesis is neither
detected nor worked around. A private name that CPython has mangled, which it does only inside a class body, is refused;
all other names mean what they say.

Partial evaluation makes every semantic decision: which values are known at compile time, types, shapes, reachability,
unrolling, inlining and state. It is a specializing interpreter that produces the residual Eel, the part of the program
that is left to run in hardware. It behaves as a pure function over an immutable tree: when a run shows that an
assumption it started from was wrong, such as which attributes are state or what a loop must carry, the evaluation
starts over rather than patching its result. Partial evaluation folds an operation only when all of its operands are
known, using the same lowering and the same operator evaluation as HIR. Algebraic identities over values left for run
time belong to the HIR optimizer, in line with the fastmath charter. The residual program consists of typed scalars.
Early returns and loop exits become real control-flow edges rather than predicated code, which leaves no semantic
decision to HIR emission. Three policies limit what the evaluation attempts. First, the compiler does not try to predict
whether running the kernel on the host would raise an exception; it reports such a failure only for an operation it must
evaluate itself at compile time. The code and data given to the compiler are trusted, and hardening against hostile
inputs is rejected as a matter of policy. Second, caution may cost a diagnostic but never a wrong value. Third, every
expansion the program causes, whether a materialized range, an unrolled loop iteration, an array it builds or an inlined
call, draws on a single budget for the size of the graph, so an accidental blow-up is rejected with a source location
instead of hanging the compiler. Two kinds of expansion are exempt from the budget. One is the call into a library stub,
the plain-Python implementation of a library function, because it is the lowering of an operation rather than structure
that the program asked for; what the stub builds still counts. The other is flattening the aggregates that arrive from
the environment, the module ports or the state.

An exit that does not end the transaction, that is, a `break`, a `continue` or the `return` of an inlined function,
leaves for the end of a region that the front end wraps around the loop, around a single iteration of it, or around the
function's body. The paths that left rejoin the others there, each supplying the values it brings. A loop that remains a
loop is no different: its body is one iteration, and it has a single back edge. Whatever follows a branch that contains
such an exit is therefore emitted once, no matter how many arms of the branch go on. The alternative is to continue
every surviving path separately, which needs no regions and gives each path its own copy of the rest of the code, but
the copies double with every exit that a path goes around. The paths into the end of a region meet two at a time,
following the nesting of the branches they left from, because if-conversion collapses only a branch whose two arms meet
by themselves (see HIR). For the same reason, a region behind which nothing is left to compute shares the end of the
region around it: in the last iteration of an unrolled loop, for example, a `continue` and a `break` lead to the same
place.

The scalar types are the `bool`, `int` and `float` of Types, all without a width; hardware formats are bound in MIR and
below. The front end deliberately departs from Python in these ways:

- Wherever an integer meets a float, the integer is converted to float first, as in C; the same happens to both operands
  of a true division `/` of two integers and to an integer passed to a parameter annotated `float`. This matches Python
  for arithmetic but not for comparisons, which Python performs exactly (`2**53 + 1 == 2.0**53` is true here and false
  in Python), nor for `min` and `max` of mixed operands, which return a float, nor for a variable that is an integer on
  one path and a float on another, which becomes a float.
- A power is a float unless its base is an integer and its exponent is a nonnegative integer known at compile time. The
  spellings that always compute in floating point, `math.pow` and `np.float_power`, convert an integer base the way the
  host does.
- Booleans take no part in arithmetic, and a condition must be a boolean: `if x` with an integer `x` is refused.
- A subclass of `int` other than `bool`, most commonly an integer enumeration, is treated as the integer that `int()`
  returns. A captured instance or a reset value is the value of its `__int__`, an annotation naming the class declares
  an integer, and calling the class converts its argument as `int` does. No other method or operator of the class is
  consulted, so `~` applied to a flag member behaves as it would on the integer.
- `and` and `or` are eager logic gates that evaluate both operands, as combinational logic does. Other conditional
  constructs still branch.

A subclass of `float` gets no such treatment. Its class could redefine arithmetic, which the hardware would then compute
the way it does for a plain float, so an instance of such a subclass is refused both as a captured value and as a reset
value. numpy's own float types are the exception. A single join rule applies wherever values meet, for example where
control-flow paths merge: an `int` meeting a `float` becomes a `float`, a `bool` joins only with a `bool`, and
aggregates join only if they are of the same kind and shape, and in the case of records, of the same class.

Aggregates come in three kinds, determined by where the aggregate came from rather than by its shape. A sequence is
immutable structure. An array is the numerical kind: it supports elementwise arithmetic, and it is the only kind that
can be mutated. A record is an immutable, typed bundle whose fields are fixed by its class. Arrays and records never
exist as aggregates in hardware. They are compile-time bookkeeping over scalar wires: at the module boundary they are
broken down into ports named by index and by field path, and only their scalar leaves reach HIR.

Mutation is allowed only where reference semantics and value semantics cannot be told apart, and everywhere else it is
rejected with advice on how to rewrite the code. This spares the compiler from modeling a heap and from escape analysis.
Persistent state is the only mutable data that outlives a transaction. The objects that hold it must share no part with
one another or with anything else the kernel captures; otherwise a later transaction would write through an alias that
the flat state slots cannot represent.

State belongs to the whole tree of components under the receiver, the object whose bound method is the kernel. Every
instance of an ordinary class that is reachable from the compilation root through chains of instance attributes gets a
canonical path, such as `self.pid.integral`, so a kernel object may hold stateful subcomponents, and any method may
write the attributes of its own receiver. A component with state that is reachable along two different paths of the tree
is rejected, since its name would then depend on the order of traversal; a cycle formed by a back reference simply leads
to the same object again and is allowed. Before evaluation, every attribute that some method may write through its
receiver is assumed to be state, so a read of it is a run-time value, and a kernel that needs one as a compile-time
constant is refused with a note pointing at the write. The compiler finds these writes in every method of the
component's class and its base classes that it can read and desugar, whether or not the kernel calls that method,
excluding `__init__` and `__new__`. Writes are resolved by object identity, never by parameter name, so every alias of a
component reads and writes the same slots. A write through an alias is accepted only for an attribute that some method
already writes through its own receiver; an alias cannot create state. An attribute whose write the evaluation never
reaches is then dropped from the state and costs no register, and a method whose source the compiler cannot read
contributes nothing. Only an attribute held in an instance's dictionary can be state; one held in a `__slots__` slot is
read as a frozen value and never written.

The interpreter treats state as a value alongside the local variables, and wherever control flow merges, state is joined
by the same join rule. State that differs across a callee's return points therefore needs no special handling. Because a
call can modify state in the middle of a statement, two checks keep stale values from being read. Both are conservative
and refuse the kernel rather than risk a wrong value. An augmented assignment (such as `+=`) to persistent state is
rejected when its right-hand side writes state, because the compiler would read the old value after that write, whereas
CPython reads it before. A reference to an aggregate held in the state, taken before a call that modifies elements of
the state attribute holding it, is refused, either where it is used or at the store that would make it stale. A call
that merely rebinds the attribute leaves old handles valid, exactly as in Python. A loop that remains in the residual
program carries only the state attributes it writes, both those it stores to directly and those that a call inside it
turns out to write, because carrying an untouched attribute around the loop would prevent its value from being folded as
a constant. A local aggregate of scalars that the loop stores into or rebinds is carried the same way, leaf by leaf, and
at the back edge it must still be the same object with the same structure: its elements may change, but its identity may
not.

A call is dispatched on the identity of the object that the callee resolves to, not on the name under which it is
spelled; a subclass of `int`, for example, resolves to `int`. The registry, the compiler's table of supported
operations, lists meanings and the spellings bound to them. A meaning is a single operation together with the lowerings
that implement it. `*`, `np.multiply` and `operator.mul` are three spellings of one meaning and share its lowerings by
identity, so they cannot drift apart. Spellings that give different answers are different meanings: `abs` keeps an
integer an integer, whereas `math.fabs` returns a float. Every operator of the subset is also a spelling, either of a
meaning or, where the rank and shape of the operands decide the answer, of an array composite (an operation on whole
arrays, described below), as `@` is. The type conversions are spellings as well. The typing rules therefore live in the
meanings, and the interpreter has no special cases for operators. The single exception is `is None` and `is not None`,
which are identity tests decided at compile time rather than meanings. A spelling may also name a special method through
which a record or a captured object supplies its value, and the meaning is then applied to that answer. Each conversion
names its own: `int` names `__int__`, `float` names `__float__`, and `bool` names `__bool__`. Only that method is
followed, never the fallbacks that the host would try after it (`__index__`, `__len__`, or the default truth value of
any object), so an object that lacks the method is refused. numpy's logical functions accept only booleans, just as
`and`, `or` and `not` do. A meaning has typed lowerings, each of which is either a single semantic HIR operator or a
composite of several operations inlined at the call. The lowering is chosen per call from the scalar types of the
operands, their domains, and, where a compile-time value distinguishes the lowerings, from that value: an exponent of
one half selects the square root, and a small whole exponent selects a chain of multiplications. A meaning without a
fixed number of arguments, such as `math.hypot`, which the Euclidean norms also use, takes the operator for the number
of arguments of the particular call.

An array composite declares no scalar domain, because the rank and shape of its operands decide what it means. It
follows numpy's own shape rules within the ranks that the subset supports. Spellings to which numpy gives different
rules are separate composites: `np.outer` flattens its operands, whereas `np.linalg.outer` accepts only vectors;
`np.dot` accepts a scalar operand, which `@` refuses; and `flatten` makes a copy, whereas `ravel` derives its result
from the array's own storage. Where the subset does not support one of numpy's rules, it refuses the code rather than
computing something different. The cross product of two 2-vectors, which numpy no longer supports and the subset still
computes, is a deliberate exception. Reductions over a whole array are built as fixed pairwise trees, so their depth
grows with the logarithm of the number of elements, each level costing the operator's latency plus the read-first cycle.
The dot product is built the same way: its terms are taken in pairs, and in each pair one product is fused into the
other with a fused multiply-add. A dot product of four or more terms that survive simplification therefore needs the
adder in addition to the fused operator. When many dot products share one multiplier and there is no fused operator, the
multiplier limits the schedule, and the additions after its last product cost a few cycles that a sequential
accumulation would not; more multiplier instances relieve this. In these routines, the library writes a fused
multiply-add itself wherever a step adds a product that nothing else reads, and it computes each difference of two
products in the cross product with Kahan's algorithm for the difference of two products. That algorithm survives the
cancellation rule of the fastmath charter because the product inside a fused multiply-add is not a value of the graph
(see HIR optimization); without `ffma`, it reduces to the plain difference. Over integers, each of these remains
ordinary integer arithmetic.

A spelling may apply elementwise over arrays of one shape, with scalars broadcast. It does so wherever the host applies
it elementwise to an array and its result stays within a type that the subset supports (an unsigned result becomes an
integer). The arithmetic operators and most numpy functions qualify; their counterparts in the `math` module and the
predicates do not. One lowering is selected per call and serves every element, so an operand whose value selects the
lowering, such as the exponent of a power, must be a scalar. An augmented assignment such as `a += b` updates an array
in place, and it is accepted only when the operator applies elementwise and keeps the array's element type. A meaning
without an HIR operator of its own, such as float subtraction or unary plus, is lowered through a small inlined stub,
once per element. This costs compile time rather than hardware, which is a price worth paying for having one meaning per
operation. Every stub is ordinary Python written in the supported subset, so each stub is its own numerical reference.

The dispatcher of a just-in-time compiler, such as numba's, is looked through to the Python function it accelerates,
both when it is called and when it is the compilation root, and it is never treated as state. A dispatcher that declares
its own types converts values rather than merely accelerating the function, so it is refused.

The guiding principle of the subset is to follow Python's semantics wherever the hardware can express them, apart from
the documented deviations, and otherwise to reject the code rather than silently reinterpret it. Kernels thus remain
ordinary executable Python and numpy code, and each kernel serves as its own reference on the host, although not a
bit-exact one. The spirit of the fastmath charter extends beyond floats: a documented deviation that keeps the compiler
simple is preferred over machinery that reproduces the host's behavior. A construct whose exact meaning the hardware
cannot express, such as an exception that depends on the data, is rejected. An exception raised unconditionally, on the
other hand, becomes a diagnostic at compile time; this is how library stubs validate their arguments with a plain
`raise`. The module boundary is explicitly typed. The parameters and the return value must be annotated; the annotations
are broken down into scalar ports, and the return annotation is checked against the inferred result. A record annotation
at the boundary, or on a field of a record, requires exactly that class, which determines the fields. The annotation of
an inlined function, by contrast, also admits subclasses, as Python does. The deprecated aliases in `typing`, such as
`typing.Tuple`, are refused at the module boundary; on an inlined function, an annotation that the subset does not
recognize is ignored rather than checked.

## HIR

HIR is a real control-flow graph of basic blocks that carries an SSA value graph. It holds purely semantic operations
over floats, booleans and integers, phi nodes where control flow merges, and jump, branch and return terminators. It is
independent of the target and unaware of hardware, and it works at the level of basic mathematics under the fastmath
charter. Its operations are typed separately for each kind of scalar instead of overloading one spelling, so the rules
for one kind can change without disturbing the others. Sharing of values respects control flow: an expression is
interned, that is, one value serves every identical occurrence, only within one basic block, so identical expressions in
mutually exclusive arms of a branch stay separate.

A branch whose condition the graph itself decides is not a branch at all. It is pruned together with everything that
only its untaken edge reached, so a guard that the optimizer can settle costs no hardware. The front end decides a
condition only by evaluating it, never by reasoning algebraically about a value left for run time. A condition that is
constant only by virtue of an identity that the graph applies, such as `x*0 == 0`, therefore survives partial evaluation
and is settled here: the branch folds into a single arm, and the other arm is never lowered. If this leaves the only
exit unreachable, the kernel provably never returns, and it is refused rather than built into a module that can never
raise `out_valid`. A merge that is left with only one value to merge is replaced by that value. This happens to the
remaining arm of a pruned branch, and to a loop header whose back edge only carries the value around unchanged, so that
`acc *= 1.0` in a loop leaves `acc` at its initial value. Folding such a merge can settle another branch, so this
folding and the pruning run together until nothing changes. A settled branch leaves behind a chain of blocks connected
by jumps. A block that is reached only by a jump from a single predecessor is fused into that predecessor. Each block is
scheduled on its own, and a block boundary also limits if-conversion and the sharing of identical expressions, so an
unfused chain would cost both cycles and operators. An empty merge block, one whose predecessors all jump to it and
which holds phis but no operations, is removed by pointing each predecessor's jump at the merge's successor and moving
its phi arms into the successor's phis; this is called merge threading.

For the branches that remain, the central decision is whether to keep a real branch or to replace it with a select. Real
branches are the default. Only the taken side executes, the merge is resolved during register allocation by placing the
arms' values in one register rather than by a multiplexer that picks between two computed values, and an untaken arm can
neither consume cycles nor report a spurious error. A `select`, a multiplexer whose two inputs are both computed, is
reserved for small, pure and cheap diamonds, branches whose two arms rejoin immediately, which if-conversion collapses
into straight-line code so that the region can be pipelined and can reuse registers. If-conversion requires every
operation in both arms to be safe to execute speculatively, because both arms will execute, and an arm that would not
have been taken must not raise an error output. Executing both arms can raise the reported lower bound on latency, since
the shorter arm now waits for the longer one, and it can lower the latency that transactions actually take, because the
branch and the fetch lag it pays disappear and the arms can overlap. Reducing the latter is the aim, although arms that
contend for one operator can lengthen it instead. The if-conversion budget (`ifconv_max_ops`), a limit on the operations
in each arm, counts HIR operations as they currently stand, so the count can err both ways: an operation that a later
lowering collapses is overcounted, and a magnitude, which later expands into about a dozen operations, counts as one.
Either error can cost cycles but never produces a wrong answer, so the budget remains a count of the operations present
rather than a prediction of what the machine will contain.

Nested tests become one test before if-conversion looks at them. Where an `if` holds nothing but another `if`, and the
two lead to the same place when their conditions fail, `if x: if y:` is `if x and y:`, and the same holds for the `or`
spellings. The inner block's operations are then computed on every path through the outer test, so they must be safe to
execute speculatively, and the test that the two make together must fit the if-conversion budget, counting the inner
block's operations and those of the outer block that its test depends on. That count grows as tests fold into a chain,
so the budget also bounds the work that the shortest path through the chain does in vain. Where the two failing paths
bring different values to the place they share, a select picks the one that the outer condition chose. The result is one
branch with two arms where there were two branches with three, which if-conversion can then collapse. This matters most
for an early exit: a `return` under two nested conditions, with code after it, otherwise leaves a shape that no diamond
covers (see Front end).

A `for` loop over a `range` with a trip count known at compile time is fully unrolled if the trip count does not exceed
the unroll threshold (`unroll_max_trips`). Above that threshold, or when the trip count is known only at run time, it
becomes a counted loop with a back edge; its step must still be a nonzero constant. A `for` loop over any other iterable
is always unrolled; only a loop over a `range` consults the threshold. A `range` stays lazy until something needs its
elements. At that point it is materialized if it is static and refused if it is known only at run time. The length of a
static range is a compile-time value and does not materialize the range. A `while` loop is peeled: each leading
iteration whose test the front end can decide is unrolled at compile time, so a loop whose tests are all decided at
compile time is unrolled completely, limited only by the expansion budget. A do-while loop, spelled in Python as `while
True if first else cond:` with a flag `first` that the body clears, has a first test that the front end can decide, so
it costs microcode but no extra datapath. From its first test that must be evaluated at run time onward, a `while` loop
is a genuine loop with a back edge. It drains fully before each new iteration, so no overlap crosses a back edge. Its
static latency counts the back edge as not taken, which gives a true lower bound; the numerical model is the authority
on how many cycles a transaction actually takes.

### HIR optimization

Optimization is deliberately very liberal, knows nothing about hardware, and is bound by the fastmath charter. The whole
sequence of passes runs to a fixed point rather than as a pipeline, because the output of every pass is input to the
others. A cascade of guards therefore collapses completely instead of only its first link, and there is no fixed order
of passes that has to be right. The result is judged at the boundary between HIR and MIR, where the graph stops
changing, so every identity and every guard gets a chance to erase an expression before it is judged, exactly as the
survivor-based refusal of the fastmath charter requires. A refusal reached through an inlined library composite may
point at an expression that the kernel never wrote. This is an accepted limitation of the composites, not of the rule.

Strength reduction treats all three scalar types with the same set of rules. Each operator that has a mirror declares
it, so that a constant operand can be moved to the right, and a product or a relation with a constant becomes the same
node whichever side the constant was written on. Negation and the bitwise complement are involutions (applying one twice
gives back the original value), so every spelling of a negation becomes the same node and `-(-x)` costs nothing; an
absolute value ignores every sign beneath it, so `abs(-x)` is `abs(x)`; folds that rely on two operands being equal, or
being complements of each other, use the same fastmath license as `x/x == 1`. A constant power of two turns a product
into a saturating power-of-two scaling, a floor division into a right shift (which is exactly floor division, including
for negative dividends), and a remainder into a two's-complement mask. No rule may create a left shift, however: MIR
feeds the machine word to the graph and reruns the optimizer in a loop that ends only because every round removes a left
shift or a magnitude and no pass creates either (see MIR). Constant float scalings compose by adding their exponents
rather than by multiplying the numbers, and a power-of-two scaling stores only its exponent, as an integer saturated to
the word. A float expression `x * 2**40` therefore builds at any width, and composing two scalings of one value cannot
itself fail. An integer scaling is built as the multiplication it is, so the machine word must be able to hold its
factor. An infinity test combined by `and` with a sign test of the same value is a test for infinity of one sign, so
`isinf(x) and x > 0` becomes a single test for positive infinity; this rewrite is made only where it removes a test that
nothing else reads.

A constant scaling of a float value has one canonical HIR form: the value itself, a scaling by a power of two, or a
product by the constant's magnitude, with a negation around it when the constant is negative. Thus `x*3.0` and `x*-3.0`
share one multiplication. Stacked scalings are composed into one, unless the combined coefficient, other than a pure
power of two, falls outside the range of normal host floats, and this happens even through an intermediate scaling that
another consumer reads; that intermediate then survives next to the composition. Two addends scaled by the same constant
become a single scaling of their sum, as long as nothing else reads the scaled addends.

A float sum whose exact value reduces to a multiple of a single term, or to a constant, is replaced by that scaling or
that number; a sum with two or more surviving terms is left as written. Thus `x - 0.999*x` becomes one multiplication,
and `(x+y)-y` becomes `x`. Every such replacement is made, because it replaces an addition with at most one operation,
regardless of what else reads the terms. A sum that is a constant multiple of another sum is not replaced this way,
because it would inherit the other sum's rounding error multiplied by the factor between them, and that error is
unbounded when the other sum's terms cancel. These replacements wait until a round of reductions has settled: the
coefficient rounds an exact ratio once, and a ratio taken over a sum still being simplified could cancel terms that the
settled sum keeps.

A fused multiply-add exists only where it is written, either by the program as `math.fma` or by a library routine on the
program's behalf, including the expansion of a magnitude. No pass fuses a product and a sum that were written
separately. If they were fused where something else also reads the product, the sum would see the unrounded product
while the other reader saw the rounded one, so `if a*b >= c: sqrt(a*b - c)` could take the square root of a negative
number. If they were fused only where nothing else reads the product, the rounding of a sum would depend on what else
happens to read its product. On a machine with `ffma`, a written fused multiply-add is still understood as the product
and the sum that it fuses, and every pass that reads either one sees it that way. When one factor is a sign or a power
of two, the product is exact short of overflow and underflow, so fusing gains nothing and the operation becomes a plain
sum. Two known factors leave their product added as a constant, and a zero addend leaves the product. A single constant
factor composes with the scalings below it, and the rules for sums (cancellation and factoring) see through the fused
operation. Whatever these rules reduce to a plain product or a plain sum is not fused, and everything else stays one
fused operation. When both factors are unknown, the product is not a value in the graph, so nothing can cancel against
it: `fma(a, b, -(a*b))` keeps the rounding error it was written to extract. On a machine without `ffma`, the fused
multiply-add is a separate product and sum from the start (see MIR), so the same expression folds to zero.

Reciprocal sharing rewrites `x / d` as `x * r`, where `r` is a reciprocal `1/d` that the graph already computes for
another reader. It is the only rewrite that makes a value depend on another existing value instead of rewriting a value
in place, so if that reciprocal were about to be removed, one division would become a division and a multiplication. It
therefore waits until the round of reductions has settled before it inspects the graph, and like interning, it shares
only within one basic block. It also rewrites `1/(p*q)` as `(1/p)*(1/q)` when both reciprocals already exist in the
block, which is the only place where that identity of the fastmath charter is applied.

## MIR

MIR owns the entire boundary between HIR and hardware: it optimizes the HIR produced by the front end, judges what
survives, and only then selects hardware. Running the optimization is not left to the caller, because the judgment must
see the final graph and no earlier one.

MIR is also where facts that the machine knows are written back into HIR. This is the direction the layering allows:
nothing in HIR may ask about a number format, but the machine may tell HIR facts about it, because a fact that became
known only at selection would arrive too late for every fold it could have enabled. The trigonometric cores measure
angles in turns (fractions of a full circle), so the operators that take radians are restated, before the optimizer
runs, in a vocabulary native to turns with an explicit conversion. A kernel whose phase is already in turns then has its
own scaling meet that conversion, and the two cancel. On a machine without `ffma`, a fused multiply-add is restated here
as well, as a product and a sum that each round separately. The word width is supplied in a loop that alternates with
the optimizer, because only a fold can reveal that a shift count is a constant. A fact qualifies only if it holds
whatever the operand is, since the optimizer's integers are unbounded and a later round may reveal an operand to be a
constant that no word can hold. A left shift by at least the word width is zero whatever it shifts. A right shift by at
least the word width yields copies of the sign bit (0 or −1) only for a value that already fits the word, so that rule
is applied later, when MIR is lowered.

A magnitude that no atan2 of the same pair in the same basic block will compute is told the exponent range of its format
and expanded into `2^-k*sqrt(sum((x_i*2^k)^2))`. Here `k` is computed on every transaction from the exponent of the
largest term, so that this term is scaled to a target exponent chosen as high as the format allows; this is why the
magnitude needs `filog2` and `fmul_ilog2`. Because scaling by a power of two is exact, the dominant square cannot
overflow, and smaller terms are kept as well as the format's exponent range allows. The target exponent is bounded on
both sides, since the dominant square must remain a normal number and the sum must remain finite, and a format that
leaves no room between the two bounds is refused. The upper bound depends on the number of terms: n scaled squares can
grow by `ceil(log2 n)` binades (factors of two), whereas two grow by one, so a format that can serve a pair may refuse a
longer vector. Only a pair can fuse with an atan2, because a pair is what the atan2's magnitude port computes. Expansion
and fusion are settled together, since expanding one magnitude can cancel an expression and thereby remove the atan2
that another magnitude was going to fuse with.

The float format is told last, once nothing else will change. A multiplication by a constant that the format cannot
hold, because it would encode to zero or to infinity, is split into a multiplication by the constant's significand and
one by its exponent, no matter who wrote the constant. A constant factor that the optimizer created, and that the
program never wrote, therefore does not get a kernel refused merely because the format cannot encode it. If the format
were told any earlier, the optimizer would immediately compose the pair back into one. In a fused multiply-add, the
exponent moves onto the other factor, which is exact unless it reaches the limits of the format, and the product by the
significand stays fused. The split needs the `fmul_ilog2` scaler; without it, such a constant is refused with a note
naming that operator. A constant whose exponent lies beyond the format's own exponent span is refused even then,
including one that the optimizer created. A pure power of two is already a scaling and builds at any exponent: its
exponent saturates to the integer word, and the product overflows to infinity or underflows to zero like any other.

Selection then binds every HIR operation to exactly one primitive, except float negation, float absolute value and
boolean inversion, which become conditioners; an integer negation is a subtraction from zero on the integer adder. The
forms that need several operations, namely the expansion of a magnitude, a fused multiply-add split into a product and a
sum on a machine without `ffma`, a constant factor split into significand and exponent, and the restatement in turns,
are the HIR restatements described above. Every operand, output and phi arm folds the chain of sign or inversion
operations of its type into its conditioner. The exception is an unconditioned operand, which simply drops the chain.
Which operators a build needs is determined by the optimized graph rather than by how the source was written. A float
product by a power of two runs on the `fmul_ilog2` scaler, for instance, and a conversion from float to integer runs on
the rounder as the integer result of a rounding. A kernel can therefore be refused for lack of an operator that it never
explicitly used.

The minimum and the maximum of one pair, the sine and the cosine of one angle, and a rounding and its integer conversion
are each selected onto a drive they share, so they become one firing when LIR is built. Only two decisions consult the
neighbors of an operation, and both belong to MIR, the first layer that knows the semantics of the hardware. One gives
operations of one block that read the same pair in opposite orders a common order (see Operators), so that `b <= a`, for
example, is read from the flags of a firing that computes `a < b`, `min(a, b)` or `a - b`. The other fuses a magnitude
into an atan2 of the same pair. The polarity of a boolean value, that is, whether it is stored as itself or inverted, is
settled once selection has seen all of its readers. Inversion is free on either side of a register, except on a phi arm,
where reading through an inversion requires either a copy into the phi's register or a second landing at the producer
(see Control flow). A relation and its complement over the same operands in one block, such as `a < b` next to `a >= b`,
are a single flag of a single firing: the flag is held in one register, and the complement is read through an inversion.
An operation whose every reader would invert it stores its result inverted instead. A value that some reader reads as
written keeps the polarity that the kernel wrote; a branch is such a reader, because it reads its condition as written
and swaps its targets rather than inverting it.

## LIR

LIR is the microprogram after scheduling, binding and register allocation. Each basic block is scheduled on its own, and
registers are allocated over the whole control-flow graph. A single wide constant pool serves both integers and floats,
and it interns each constant by its type and its encoded machine value: a float by its encoded magnitude, with the sign
supplied by the reader's sign control, and an integer by its whole word. Float literals of equal magnitude therefore
share one word whatever their signs. A wide result is never conditioned by its producer; its sign is folded into
whatever reads it. A boolean result, on the other hand, may carry an inversion, which is folded into the write to its
register.

Storage is a sparse register file synthesized for each kernel. The read multiplexer of each operand port covers only the
sources that the port actually reads, and the write selector of each register covers only the sources that the register
actually takes (see Backend for the encoding). A full crossbar, in which every port can reach every register as in a
conventional CPU, was tried and abandoned, because its read and write multiplexers made the timing untenable.

### Scheduling

The LIR scheduler performs pipelined list scheduling within each block. Ready operations are issued in the order of
their critical paths, each on the earliest cycle at which its operands are ready and an operator instance is free.
Operations with critical paths of equal length are common, and when they compete for an instance, the order among them
can decide how long the block takes. No single rule is best for every block, so the build tries a few of them on each
block and keeps another where the program as a whole gains (see Control flow). Operator latencies are fully static and
independent of the data. A latency may depend on the firing's immediate, but the immediate comes from the microcode, not
from the data. The whole schedule is therefore computed at compile time, and the backend replays it with a cycle counter
and needs no scoreboard, the hardware that tracks which results are ready. The latency model is load-bearing, not
advisory: the backend commits each result at its issue cycle plus its latency without looking at the operator's
`out_valid`, so an inaccurate latency is a correctness bug. A primitive's latency is the timing of the operator block
that an instance running only that primitive would render. As ZKF guarantees, every specialized operator block from
which the RTL is rendered keeps that timing, so the two cannot drift apart (see Operators).

Every kind of result, pooled or inline, on either register bank, follows one cycle-accurate timing model built from two
named quantities: the fetch lag and the read-first cycle (see issue, commit and landing in the Glossary). The two banks
and the different kinds of results are therefore instances of a single model rather than separate hand-written cases,
and chains of boolean logic and type conversions can be scheduled back to back. Latching the write-back of each result,
or its read address, was tried and dropped: it behaved inconsistently across the different kinds of results and
needlessly delayed short installs.

An operator's `instances` option is an upper limit rather than an exact count: only the copies that the schedule binds
are emitted, and a firing that finds every instance still busy waits until one is free. The scheduler's binding of a
firing to an instance is only a starting point. The register allocator may move firings among the instances that were
actually built, without changing any issue cycle or the number of instances.

The combination of read-first registers and the extra cycle it costs, instead of forwarding a value written in the same
cycle, is a deliberate trade-off. Forwarding would remove the extra cycle, but its multiplexers would grow with the
product of the number of read ports and the number of write ports, which does not scale, while the extra cycle is hidden
by pipelined overlap.

### Register allocation

Register allocation works over the whole control-flow graph. Two values may share a register unless the cycles during
which they occupy it overlap, judged block by block under the read-first rule; values that overlap are said to
interfere. Assigning registers under this rule is called coloring. Awareness of paths comes for free: the two arms of an
`if` are never live in a common block, so their temporaries reuse the same registers, and a heavily branched kernel
needs only a handful of wide registers. On the wide bank, the allocator minimizes the steering plus the register price
multiplied by the number of registers it uses beyond those fixed in advance for the inputs and the state slots. The
steering, not the number of flip-flops, is the cost that matters on an FPGA, and no value is ever moved out to memory.
Three decisions share that objective and one search: the register of each value, the orientation of each firing
(following Chen and Cong), and the instance of each firing whose operator has several. The search is simulated annealing
starting from a greedy initial allocation. It is deterministic and ends with a descent that accepts only improvements,
so its result is never worse than that initial allocation. The boolean bank is allocated first: its allocation depends
on nothing the wide bank decides, while a wide inline operation such as a select reads a boolean register, and the wide
allocation must know which one. Its objective is close to a pure count of registers, plus the copies that phi arms and
slot installs still need.

Coalescing phi arms eliminates most install copies. Before registers are assigned, each phi is merged, where possible,
with the values of its arms, which then flow directly into the merged register without a copy. The mutually exclusive
arms of a diamond do not interfere, so they usually coalesce away. A copy that survives is an ordinary source of the
register's write selector, so a real branch merge can still cost a multiplexer arm. Coalescing changes registers but
never values; however, the surviving copies determine which installs at the end of a block need an extra terminator
cycle, so the program layout and the cycle counts can change with it.

Persistent state slots are updated in place on both banks wherever possible. A live-out is written directly into its
slot's register, and because reads come first, an update within the same frame, such as an accumulator, reads the old
value and writes the new one without a copy. An update whose "unchanged" arm is the slot's live-in coalesces onto the
slot. Where an update in place is impossible, the slot is installed by a copy. This happens when the old and the new
value genuinely overlap, when a sign or an inversion has been folded, when the value is one that the slot cannot produce
itself (an input, a constant, or the value of another slot), or when another slot ends on the same value, since at most
one of them can hold it in place. On the wide bank, the install is either an ordinary microcode copy in the block that
ends the transaction, placed as soon as the old live-in has been read, or a handshake-gated write at the release,
sampled at the exit like an output. The boolean bank always uses the latter. The early copy is used only when its source
is an input or a value computed in the final block; for any other source it is not known to be cheaper than the write at
the release. Which of these methods a slot uses is one explicit decision of the allocator.

### Control flow

A `branch` is a real transfer of control: the PC jumps, the operations on the untaken side never run, and the latency is
whatever the executed path costs.

A block's terminator must wait for every result landing in the block that the block does not hand over to a successor,
including the installs at the block's end. A source register that another install of the same block writes is always
read strictly before any such write lands, which keeps loop-carried phis that refer to each other, such as a swap,
correct. Overlap across block boundaries then lets a block's frame end before its results have landed, provided the
block does not end the transaction, has no installs, and every successor has only one predecessor. The frame then ends
with the last step on which a firing reads its operands or has its result written, provided any error outputs have been
captured and the branch condition has landed. A spill therefore cannot reach the wrong path: the results still in flight
land in the frames along the one path that is taken. Since an instance is busy at most until the step whose control word
writes its result (see Operators), and the frame never ends before that step, no instance is still busy when the
successor's frame begins. A successor with several predecessors, such as a merge or a loop header, never receives a
spill, so a single pass that visits every block after its forward predecessors settles which results spill into which
frames, and no overlap crosses a back edge.

Two rewrites remove the copies that a merge leaves behind, and the benefit of neither can be judged locally. The first
concerns an arm block that contains nothing but the installs of phi arms. Such a block costs its path an entire frame,
so the build may bypass it: the block's only predecessor then branches directly into the merge and performs the arm's
installs at its own end, on every edge leaving it. This is sound only on a forward edge, where the merge does not
dominate the predecessor (control can reach the predecessor without passing through the merge), so that no use of a
merge phi can be reached from the predecessor except through the merge; an arm on a loop's back edge keeps its block.
Bypassing can have costs elsewhere. A predecessor that used to overlap with its successor may have to drain instead, and
the register of a merge phi, which must then avoid the values that the predecessor keeps live toward its other arms, may
lose the chance to take another arm's value in place. The second rewrite concerns an arm that cannot coalesce, because
its value outlives the merge or because another value occupies the merged register. Such an arm is installed by a copy
at the end of its predecessor, and the value can instead land in the merged register at its producer: either as a second
landing of a pooled firing's output port, or as a second write of an inline expression, carrying the arm's inversion if
it has one. The sign of a float arm is never written by its producer, so that copy stays. When a later second landing
makes an earlier one useless because the copy is needed anyway, the earlier one is abandoned.

A third rewrite is independent of merges: it schedules a block anew under another rule for choosing among operations
with critical paths of equal length, preferring either the operation written first, or the one that the most other
operations wait for and then the one written first or last. It is proposed for each block that would end sooner, but a
shorter block is not always a shorter path, because the block may hand its last results over to its successor later than
before.

The rewrites are tried on the installs that remain after coalescing, which is cheap compared with register coloring, and
the length of a path is the sum of the PC spans of its blocks. A rewrite is kept if it shortens some block and lengthens
none, because a rewrite that lengthens a block trades latency between paths. Bypassing an arm block behind a predecessor
that overlaps its successor does exactly that, by forcing the predecessor to drain into the merge. The registers,
multiplexer arms and operator instances (within each operator's configured count) that a rewrite may cost are not
weighed against the cycles it saves: speed comes first, and an operator's configured instance count is the user's
permission to use every one of those instances.

## Backend (VLIW/ZISC)

The Verilog backend translates LIR mechanically. Its controller is a microcode read-only memory (ROM) holding one
pre-decoded VLIW control word per step, written as a synchronous `case` statement over the fetch PC, the PC that
addresses the ROM and runs the fetch lag ahead of the executing step. Every synthesis tool recognizes this form as a ROM
and maps it appropriately, either to lookup-table (LUT) logic or to block RAM. The alternative form, an array filled by
an `initial` block, is flattened into logic by some tools and forced into a slow block RAM by others, even when it is
tiny. The ROM occupies its own clocked block, which is the only permitted second `always @(posedge clk)` in the module,
because this dedicated form is what makes the tools infer a ROM. The RTL stays neutral with respect to tools: synthesis
attributes, such as an attribute that selects how the ROM's read register is mapped or a keep attribute on a net that
the synthesizer must not restructure, are passed in through the options, and the synthesis flows supply their own. The
ROM is read through a short fetch pipeline of three registers (a copy of the PC that addresses the ROM, the ROM's read
register and a routing register), so that the controller consists of short paths between registers rather than a wide
combinational cone. The copy of the PC is loaded together with the PC itself, so a control word acts two cycles after
the PC addresses it, which is the fetch lag. Under static scheduling the fetch lag costs no throughput within a block,
but every transfer of control that must wait for a result, such as a branch on a computed condition or each iteration of
a loop, pays the fetch lag again. To keep the controller's paths short in the same way, `in_ready` is a register that
the sequencer, the logic that computes the next PC, sets together with that PC, so that the wide fan-out of the input
loads' write enables starts at a flip-flop rather than behind a decoder of the PC.

The sequencer holds the PC only at the two boundaries of a transaction, where inputs are accepted and outputs are
released. Steps with nothing to do carry an explicit no-operation (NOP). Each fetched word is accompanied by a flag that
is high only for the steps of a live transaction and low for every word fetched while the PC dwells. While the flag is
low, every operator's `in_valid` is held low and every register's write opcode is held at the code that keeps its value,
so idle fetches change nothing and the word at step 0 can carry real work.

Reads and writes are routed the same way. A read opcode for each operand port selects that port's source, and a write
opcode for each register selects that register's next value, with code 0 meaning that the register keeps its value. An
operator output, an inline expression, and a move of a phi arm, a constant or state are all just sources that a write
opcode can select. Away from the two boundaries, no read or write is enabled by decoding the PC: each is selected by an
opcode in the current control word, and the PC matters only through which word control flow fetches. A control field
that is constant across the whole program is driven by a constant net and lifted out of the ROM, so that synthesis can
prune the logic it feeds. Each flag of the sign control on an operator's float operand port is a field of its own, so a
flag that never varies, such as an absolute value no firing of that port takes, leaves the ROM too.

Storage is sparse. An operand port or register with several microcode-selected sources selects among them with a `case`
statement over its own codebook, the list of sources it selects from, indexed by its own dense opcode (see Fabric-area
exploration for why a `case` statement is used). An endpoint with a single source needs no selection, and a read port
with a single source has no opcode field at all. Every opcode is sized for its own codebook, never for the index of the
whole register file, so the ROM word stays narrow. Constant operands are fixed nets that a read opcode selects; they are
never stored in the ROM word.

Errors do not stop the machine; they are informative. The error outputs of each instance are combined by OR into a
global `err` signal, gated by that instance's commit window, which consists of the steps on which some register's write
opcode selects that instance's output. An `err_pc` register records the executing step of the most recent error and is
cleared at every accept. Step 0 also stands for "no error". A firing issued on step 0 with zero latency would commit on
step 0, so every primitive of an operator with an error output must take at least one cycle; the current operator blocks
do, and the compiler checks it.

Reset follows the strategy of the vendor guides listed in the References: it covers the control registers and the
persistent state registers, and nothing else. The fetch registers are not reset either: under reset, the sequencer
drives the next PC to step 0, so the fetch pipeline still settles on the first word. Leaving the fetch registers without
reset also lets a flow that maps the ROM into block RAM pack its read register into the RAM's output register; whether
it does so is up to the flow (see Fabric-area exploration).

The operator modules are private to the kernel and are named after the kernel and their configuration, so several
kernels can coexist in one design. They are converted with no initial values on their flip-flops, so that synthesis can
prune the logic that a constant input leaves unused.

### Numerical model, testbenches and report

The numerical model emulates everything the emitted Verilog does except its error outputs, bit for bit and cycle for
cycle, without emitting or simulating it, so that the synthesis logic can be verified at the level of LIR during large
refactors. It is bit-exact because it evaluates every pooled firing on the operator block that its instance renders,
using ZKF's bit-exact reference for floats and Holoso's own integer operator blocks. It is cycle-exact because it
mirrors the fetch PC, the register files and the sequencer of the RTL. The model keeps its LIR private, so that LIR
never becomes part of the public API. It exposes the kernel's logical signature as read-only metadata, with each port
given as a logical name and a scalar type, so that a driver chooses the encoding of a port by matching its type. A small
buffer of results in flight stands in for the operator pipelines. A result is computed when its operands are sampled but
written only when it lands, exactly as in the hardware, so the model remains correct when blocks overlap and can run an
arbitrarily deep loop in bounded memory.

The generated RTL testbenches (currently based on cocotb) run the RTL simulator in lockstep with the numerical model,
cycle by cycle. On every cycle they check that `out_valid` agrees, which verifies latencies that depend on the data, and
that the output bits match whenever the output is valid, including under back-pressure. Users verify their original
Python against the model themselves. Co-simulation cannot detect a fault in scheduling, binding, register allocation or
overlap, because the RTL and the model share the LIR, so an LIR that is wrong but consistent passes. The project
therefore also checks the model against an interpreter of the unscheduled MIR, which shares nothing with LIR, and it
checks the front end by comparing the unoptimized HIR with the original kernel run under CPython, before fastmath
rewrites can change the answer.

The model does not emulate the error outputs, and the generated testbench asserts `err_pc == 0` for every test vector. A
transaction whose defined answer includes a raised error output, such as `x // 0` with an input `x` or a float division
by zero, therefore cannot be co-simulated end to end. The testbench also limits a transaction to 2^20 cycles, so a valid
loop that legitimately runs longer, such as a counter driven by an input or a counted loop over a huge static range, is
reported as a runaway; the numerical model has its own, much higher limit.

The HTML report must give its readers an exact representation of what the generated core does, not a simplified or
approximate view, because it is the tool for understanding and debugging what the compiler did. It draws the static
program, with one row per step, rather than the trace of one transaction. The repeated visits of a loop and the dwells
are folded onto their rows, and an install at the release, drawn on the exit row, commits in the RTL only at the
release, however many cycles of back-pressure later that is. The shading that shows where a value resides is computed
from liveness over the paths of the control-flow graph; correlated branches may cause it to shade too much, but never
too little.

## Fabric-area exploration

The synthesized fabric is dominated by the read multiplexers of the operand ports: on a kernel with heavy register
pressure, such as the update of an extended Kalman filter (EKF), they account for roughly 60 to 65 percent of the LUTs.
The number of sources that each port reads is close to the lower bound set by interference, since the values a port
reads are mostly live at the same time. The multiplexers therefore reflect genuine liveness rather than slack in the
allocation, which limits what most measures can achieve, and the little slack that remains is the annealer's to find.
The results below were measured end to end with Yosys and nextpnr for the Lattice ECP5 family, with Lattice Diamond and
with Vivado, and they are recorded here so that the dead ends are not explored again.

Adopted, none at a cost in area or in f_max, the maximum clock frequency:

- Read and write multiplexers written as a `case` statement over the endpoint's dense opcode. The alternatives were an
  indexed part-select from a packed bus that gathers all sources, and a constant selector built from nested ternary
  operators. The `case` form was the smallest and fastest encoding on every flow, while nested ternary multiplexers were
  catastrophic. The variable offset of a part-select is a multiplication, which at a word width that is not a power of
  two makes Lattice Diamond's synthesizer infer one DSP tile per operand; a `case` statement involves no offset
  arithmetic.
- A single annealer over registers, operand orientation and instance binding (see Register allocation). It replaced a
  greedy coloring followed by an exact port assignment solved as a mixed-integer linear program (MILP); refining that
  coloring by annealing had no effect. The annealer saves a few percent of LUTs on the EKF under Vivado at no cost in
  latency, and its orientation move matches the result of the MILP. It is based on Chen and Cong.
- The microcode ROM in block RAM on Vivado, by means of the flow's ROM attribute. Without `rom_style = "block"` on the
  ROM's read register, Vivado keeps the `case` ROM in LUT logic, which costs 5 to 10 percent of a machine. A ROM written
  as an initialized array was tried and rejected: Yosys then forces every ROM into a block RAM, whose clock-to-output
  delay limits the short kernels, and Diamond places the design worse. The `case` form leaves both tools unaffected, so
  the attribute belongs to the flow.
- A write opcode for each register and a grouped input load. This symmetry between reads and writes folds every write
  enable, write address, constant-pool selector and boolean inversion into one tiny opcode, at a modest cost in ROM.
- Explicit don't-care values in the high bits of a register that a float leaves unused, which exist only where the
  integer word makes the register file wider than the float. Only Diamond's synthesizer rewards this, but it does so
  decisively: about 3 percent fewer LUTs over the whole flow, and a higher f_max on every kernel with such a gap,
  growing with the gap. Vivado and Yosys remove the dead bits either way. Filling the constant pool with don't-care
  values was measured to have no effect, because the high bits of a constant are dead wherever it is used, so it was not
  done.

Resource sharing in Lattice Diamond's synthesizer, the Lattice Synthesis Engine (LSE), folds mutually exclusive
arithmetic onto one adder behind operand multiplexers. It is adopted, at a price that a keep attribute (see Backend)
limits. LSE maps a ROM into block RAM only when sharing is enabled, regardless of the coding style or attributes, and
then needs no setting for the ROM style. Without sharing, the lookup tables of exp2 and log2 stay in LUT logic, which at
a 36-bit significand is many times the size of the whole machine. The microcode ROM moves into block RAM as well, which
saves its LUTs; a path from the ROM into an operator then calls for that operator's input stage. The price is a longer
path through each shared adder, and a keep attribute pins the nets where this made a kernel miss its clock target: at 44
bits, the floor correction of the integer divider closes at 115 MHz with the keep and only at 100 MHz without it.

The allocator trades registers for multiplexer arms at the price set by `regalloc_register_price` (2.0), and across the
example kernels these trades go both ways: the EKF kernels spend registers to remove arms, while foc and imu_fusion
spend arms to remove registers. Across the measured kernels, the outcome changes only where the price crosses one arm
per register, the point at which the trade becomes free. At or below that point, the allocator splits write selectors
into registers with a single writer each, saving about 1.5 percent of LUTs at the cost of as many flip-flops; f_max
improves only on small kernels that are already far above their target, and some kernels no longer meet their clock
target under Diamond. Above that point nothing changes. The price therefore stays at 2.0.

Operator replication (`instances`) trades area for latency and pays for it in multiplexer arms, but it is not an area
loss: under the annealer's binding, a second multiplier shortens the EKF transaction at the cost of only a few more
LUTs.

Pinning the microcode ROM under LSE resource sharing was measured to have no effect. Over ten kernels, leaving the ROM
in block RAM, forcing it into logic through its attribute (which LSE honors only partly), and marking its routing
register to be preserved (retiming moves it anyway) came within one percent of each other in the geometric mean of
f_max. Only the first saves LUTs, so nothing is pinned.

Noise from place and route limits such comparisons. A netlist difference of a single LUT, caused by a keep attribute on
one net of the scaler, moved the f_max of an unrelated kernel by 8 percent, and any perturbation can move a design that
is within a few percent of its target by that much in either direction. A single on/off comparison therefore cannot
attribute any effect smaller than the 15 to 40 percent shown by the real regressions caused by sharing, and a keep
attribute is adopted only where its benefit holds at two widths.

Explored and rejected for kernels limited by register pressure:

- A register file in LUT-based RAM. A workload with many writes per cycle needs a live-value table that costs as many
  LUTs as the flip-flops and multiplexers it replaces; splitting the file into banks helps only when the sets of
  accesses partition cleanly.
- Capping the size of the register file by scheduling under a pressure limit. The register count cannot drop below the
  peak liveness, so this trades a large loss in latency and f_max for a gain of a couple of percent.
- Using the fused multiply-add to reduce area. It increases the traffic of read operands (three operands instead of
  two), which enlarges the total multiplexer area despite there being fewer operations. The fused operator is a
  numerical feature (one rounding instead of two), so a kernel limited by register pressure should leave `ffma`
  unconfigured.
- Operand collectors, which are copies that move values away from the ports that read from the most sources. A copy only
  relocates fan-in rather than removing it, unless it collapses a fan-in cone (Appel and Supowit). A net gain requires
  moving a value onto a target that the same ports can reach but that is not live at the same time, which the
  interference lower bound rules out, and copies on the shared operator also cost cycles. Placement on the producer side
  is the alternative cited in the literature (Terechko et al.), while the operand collectors of graphics processors
  (Gebhart et al.; CORF) stage frequently used operands to save access energy, not static multiplexer area.
- Variants of the allocator that lost to the single annealer: an exact rebinding after coloring (minutes per kernel for
  a few arms), exact joint solving (which does not scale), a hard limit on write selectors and a register price that
  rises during annealing (the fixed price does their job), and alternating exact rebinding with recoloring (made
  redundant by the joint moves).
- A nonlinear cost of multiplexers, whether matched to the fabric (a staircase of six-input LUTs, or the multiplexer
  area measured for each flow) or not. It gave no f_max gain beyond the noise from reseeding the annealer, and mostly
  more area; the gains of the measured tables came from the cheaper register they imply.

Trades of latency for area, set aside because latency is a real cost and the area gain did not justify it:

- A distributed or banked register file with scheduled copies between banks (the Regular Distributed Register
  microarchitecture of Cong et al.). Banking narrows the multiplexer of each port but serializes the schedule. On the
  EKF, whose multiplexers are already at the interference lower bound, it is not worthwhile.
- A shared read bus with vertical microcode (one operator per cycle and two shared operand buses). It saves a modest
  number of LUTs in total at a large cost in latency, without harming f_max, and was not pursued.

## Deferred

More aggressive overlap across blocks: letting a block's remaining result-writing steps run in its successor's frame
would remove the tail that each block still waits for. This would require copying those write fields into the first
steps of every successor. Overlap would still stay disabled across every edge into a block with several predecessors.

Merge threading in HIR removes an empty merge block, but it leaves the merge block in place where a merge phi is read
somewhere other than in a phi arm of a successor. Threading that case would require rematerializing the phi as a
loop-header phi that refers to itself, which has not been proven to work with the emitter and is not worth its narrow
benefit.

Integers have no modular or unsigned types. Possible future answers are to infer wrapping or unsigned operations from
neighboring constant masks, or to check a mask's modulus against the width that its addend needs.

Saturation is invisible in the numerical model, which is where wrong answers appear first (see Types). An accumulator
that saturates instead of wrapping around shows up only as wrong numbers, with nothing pointing at the operation that
saturated. A saturation flag in the model, or an assertion that the user can enable, would point at such a defect
immediately, which would be worthwhile for a datapath whose defining property is saturation.

The generated testbench cannot co-simulate a transaction whose defined answer includes a raised error output (see
Numerical model). Allowing an explicit test vector to declare its expected `err_pc` would close this gap for both
integers and floats.

A second synthesis mode, in which several methods of one instance share its state and a run-time input port selects
which of them runs.

## References

- L. Chen, J. Cong. Register Binding and Port Assignment for Multiplexer Optimization. ASP-DAC 2004. The basis for the
  allocator's orientation move (the assignment of operands to ports).
- J. Cong, Y. Fan, et al. Architecture and Synthesis for Multi-Cycle Communication (the Regular Distributed Register
  microarchitecture). ISPD 2003. Banking plus scheduled copies between banks.
- A. Terechko, et al. Inter-cluster Communication Models for Clustered VLIW Processors. HPCA 2003. Placement on the
  producer side, preferred over copies made after the fact.
- M. Gebhart, et al. A Compile-Time Managed Multi-Level Register File Hierarchy. MICRO 2011; S. Asghari Esfeden, et al.
  CORF: Coalescing Operand Register File for GPUs. ASPLOS 2019. Small operand register files close to the operators,
  staged by the compiler to save access energy.
- A. W. Appel, K. J. Supowit. Generalizations of the Sethi-Ullman algorithm for register allocation, 1987. Why a copy
  relocates the cost of steering unless it collapses a fan-in cone.
- AMD UG949, Vivado Design Methodology, "When and Where to Use a Reset." Intel Hyperflex Architecture Handbook,
  "Synchronous Resets Summary" and "Reset Strategies."
