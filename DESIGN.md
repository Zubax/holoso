# Holoso design

>*Perfection is achieved not when there is nothing more to add, but when there is nothing left to take away.*

Holoso lowers a small subset of Python (numerical control/DSP kernels) into vendor-neutral, synthesizable Verilog.
See `README.md` for scope and `PRIOR_ART.md` for why existing tools don't fit.

THIS IS NOT A SPECIFICATION. It records the architecture we are building toward, capturing design intent rather than
implementation detail -- the code is the low-level reference. Many of the trade-offs here won't survive contact with
reality, and we discard and redesign freely. Do not pollute this document with exact code references or
verification-suite mechanics. Read the representative examples under `examples/` to understand the motivation.

## Direction

Build our own compiler. The differentiating work is the front/mid-end: partial evaluation of Python, shape inference,
and operator scheduling for a resource-shared FSM. No external HLS gives us this for Python, and most would force a
pipeline-oriented optimizer we don't want. We delegate only to lightweight Python tools where it clearly pays.

The target is a specialized program, not a pipeline. We synthesize a sequential FSM (a zero-instruction-set computer,
ZISC) that time-multiplexes a few shared operators over a register file. We do not pursue a constant or near-1
initiation interval like a streaming pipeline: the latency is whatever the scheduled program costs -- for a fixed
control path an exact, statically known cycle count from the per-operator latency model -- and the II follows from it.
This is a compiler problem more than a circuit-design one.

Compilation is deterministic and reproducible for fixed inputs and dependency versions: identical input produces
byte-identical output (except diagnostics and reports), achieved by sorted iteration over name-keyed merge points and
a fixed seed for every stochastic optimization pass. The Yosys converting the operator modules counts among those
versions; each converted module's banner names it.

Optimal or refuse: Holoso builds the optimal kernel for its configuration -- no wasted fabric, no wasted cycles, no
padding -- or it raises, naming the option and the reason. Making a configuration that does not fit build anyway, by
working around it, is an anti-goal. Holoso does not police operator configurations: what an operator's block refuses
propagates as the block's own exception.

### Fast math philosophy

We encourage departure from IEEE 754 where it makes sense for numerical control/DSP (e.g., drop NaN, subnormals,
and the negative zero).

The optimizer does not model the hardware -- the easiest rule here to break, and breaking it looks like diligence.
Constant folding and constant evaluation run in the compiler's own arithmetic (integers of unbounded range, floats at
host precision), never in the target format, so a folded result MAY differ from what the hardware datapath computes
for the same expression; that is designed, not broken. Never add a guard that declines a rewrite because the hardware
would answer differently, and never consult a numeric format to decide whether a rewrite is legal. That binds the
optimizer's own passes, never the layer that knows the machine, which may substitute facts back into the graph and
hand it to the optimizer again (see MIR).

Optimization identities are provided for what the compiler cannot see. Over an operand of unknown value they hold
whatever that value turns out to be; the absence of NaN is a significant enabler:
commutativity, associativity, and distributivity; `x/x == 1` (even for x=0);
`x/y == x*(1/y)`; `1/(x*y) == (1/x)*(1/y)` (which parts company at `x=0, y=inf`, where the left is an infinity and the
right a zero); `x*0 == 0` (even for non-finite x); `0/x == 0`; `x+(-x) == 0`; `(-x)*y == -(x*y)`;
`int(float(i)) ≈ i`; `float(int(f)) == trunc(f)`; and a sum read as a linear combination, which distributes a
constant across it, rounds the distributed constant, and cancels terms that sum to zero. The list is extensible on
the same principles.

That last one carries further than the rest. Cancellation is read from the terms alone, never from why they were
written, so Kahan summation, TwoSum and Dekker splitting reduce to the arithmetic they compensate; and the answer's
own coefficient is rounded, which wins where the written difference cancels and can lose where it does not.
Examples:

- `3x+3y` ⇒ `3(x+y)` -- three roundings to two; example:
  - x=0.1 y=0.7 written 2.4000091552734375 answered 2.399993896484375
  - x=7.7 y=0.3 written 24.0001220703125 answered 24.0

- `x - 0.999x` ⇒ `fl(0.001)·x` -- the written difference keeps none of its operands' digits where the form keeps all
  of them; over 2000 points of x in \[0.5, 4\] at e8m36, RMS ulps of the result 243 against 0.265.

Error-bearing operations are elided and reordered freely -- what the optimizer deletes signals no error, and what it
moves signals its error elsewhere. Bit-exactness, agreement with host Python, and IEEE 754 conformance are anti-goals;
a test that asserts the datapath's answer for a foldable expression is defective by definition.

Where every operand IS known, no identity applies and ordinary arithmetic decides: constant evaluation is the same
expression in Python and nothing more, each operator answering as its own registered reference does -- the numpy
variant where the math module disagrees, so `log2(0.0)` folds to the `-inf` the hardware computes and a rounding
passes an infinity through where `math.floor` raises. Where the reference raises, or would answer NaN, there is no
value and the build is refused (`math.sqrt(-1.0)`, `inf - inf`, `1 << -1`); where it returns a value the fold takes
it, infinities included -- Python is not consistent about which is which, and neither are we, since chasing a
consistency the language does not have would mean inventing an answer. Nothing else stops a FOLD: not size, not
representability in the target format. A constant the machine must HOLD is another matter: one whose encoding
crosses between finite-nonzero and zero or infinity is refused at selection rather than silently becoming what it
encodes to, integers and floats alike. Only a constant that materializes is asked -- one an operator absorbs, such
as a float's power-of-two scale, never becomes a word and is never refused.

The two halves diverge, by design: `x/x` rewrites to `1`, so the hardware answers 1 even when `x` is zero at run
time, while `0.0/0.0` written out is refused at compile time.

The error sidebands report INPUT-DEPENDENT failures; an expression that denotes no number is a program defect and is
refused -- but only the kernel's own expressions are. Unrolling and inlining SUBSTITUTE values, so the compiler
manufactures such expressions itself (`for w in [1.0, 0.0]: if w > 0.0: x / w` becomes `x / 0.0`), and convicting one
of those would be the compiler answering for its own transformation. Refusal is therefore SURVIVOR-BASED: an operation
naming no number raises an internal signal rather than an error, every speculative fold catches it and leaves the
operation as written, and a single sweep at the HIR-to-MIR boundary refuses whatever is still there -- an expression no
identity erased, no guard excluded, and nothing left dead is the program's own. An operation naming no number is one the
compiler cannot NAME, so every identity treats it as any unknown: `x/x` is 1 even when `x` is `inf - inf`.

This is a LICENSE, not a PROMISE: an expression known to fail on every run MAY be refused, but the compiler does not
undertake to reach everywhere, so two spellings of one kernel can disagree -- one refused, the other built -- at no
cost beyond a missing diagnostic (the arm is dead either way, the emitted hardware identical). A MISSED refusal is
never a defect; a WRONG answer always is.

## Pipeline

```mermaid
flowchart LR
    Python[Python] -->|front-end| HIR[HIR]
    HIR -->|optimize / judge / lower| MIR[MIR]
    MIR -->|schedule / bind / regalloc| LIR[LIR]

    LIR -->|backend| Verilog[Verilog]
    LIR -->|backend| Testbench[Testbench]
    LIR -->|backend| Report[Report]
    LIR -->|backend| Model[Model]
```

HIR -- "what to compute": SSA dataflow inside a control-flow graph with real branches. Target-independent and semantic;
it does not know how an operation is implemented.

MIR -- "which hardware to use": selected primitives over typed nodes, still unscheduled. This is the first stage
allowed to inspect hardware operator configs or operand numerical limits.

LIR -- "the microprogram": the scheduled, bound, register-allocated op stream for the synthesized machine, over typed
storage (a shared wide data register file and a separate 1-bit boolean bank). LIR owns scheduling, binding, and register
allocation, and is RTL-controller-agnostic -- the seam where a second controller backend can be added later.

Backends -- Verilog, testbench, HTML report, numerical model, and possibly other HDLs later. The numerical-model backend
gives bit-exact, cycle-exact emulation of the emitted HDL, so the synthesis logic can be stabilized down to LIR before
the slow HDL-emission/simulation iteration begins.

## Glossary

- Issue / commit / landing -- the three cycles of a result: an op issues when the schedule dispatches it (operands
  are sampled a fetch lag later), commits its result at `issue + latency`, and that result lands (first becomes
  readable) a further fixed latency later; a consumer reads at the landing, not the commit.
- Operator -- one kind of physical streaming module as configured (its block, ports and instance budget): the
  resource-sharing key and the owner of the hardware. The public options configure operators by kind.
- Block -- an operator's configuration: a ZKF operator, or one of Holoso's own for integers. It gives the timing, the
  bit-exact reference arithmetic and the RTL.
- Immediate -- a block input that is neither an operand port nor part of the handshake, such as the adder's `sub` or
  the rounder's `round_mode`. Each primitive running on the operator gives every immediate a value of its own, which
  chooses the operation (and, on the CORDIC alone, the timing). An immediate the firings on an instance set to
  different values is a field of the microcode word; data constants are not immediates but operands, read through the
  operand's read multiplexer from static `const_N` nets. An operator may have any number of immediates of any shape:
  that today's have at most one, each one bit or an enumeration, is a coincidence, not a requirement.
- Drive -- an operator with a value on each of its immediates: one way of activating its block. Every primitive of a
  drive reads the same operand ports at the same timing, those of the block an instance running it alone renders.
- Primitive -- what an operation computes: a signature with one result, bit-exact reference semantics and a rendering.
  A MIR operation is one use of a primitive.
- Pooled primitive -- a primitive running on an operator (fadd, sin, a < b, ...): one result of one drive of it,
  time-multiplexed with every other primitive on that operator across all their uses.
- Inline primitive -- a combinational primitive with no operator (boolean logic, select, cast) emitted as a single HDL
  expression.
- Spill -- NOT a register spill to memory: a value whose landing extends past its block's terminator into a
  single-predecessor successor; the cross-block software-pipelining overlap.
- Install -- a copy that writes a value into a persistent-state slot or a merged-phi register at a block boundary,
  used when coalescing could not make the write free.
- Coalesce -- merging a phi and its identity-arm predecessors onto one register so the install becomes a no-op.
- Slot (state slot) -- a register holding persistent state across transactions (e.g. `self.x`), committed in place.
- Drain -- the cycles a block's terminator waits past its last commit for in-frame writebacks to land.
- Fetch lag -- the depth by which the control-fetch pipeline leads the executing step; every operand is sampled at
  `issue + fetch lag`.
- Read-first -- within a cycle a register read returns the OLD value, before any same-cycle write: the origin of the
  +1 dependency edge between producer and consumer.
- Dwell -- the PC stalling at a hold point: pc 0 (accept, awaiting `in_valid`) or an exit (present, awaiting the
  result being taken before restarting).
- Handshake -- the ready/valid pair at each end of a transaction: `in_valid && in_ready` accepts the inputs (the
  accept edge), `out_valid && out_ready` releases the outputs (the accepted-output edge). A handshake-gated write is
  a register write one of these edges selects instead of the microcode: an input load at accept, a boundary state
  install at release. A handshake arm is that write seen as a mux arm: one input of the register's write select,
  chosen by the handshake edge rather than by the register's write opcode, and priced by the register allocator
  alongside the opcode-selected arms. A register carries at most one.
- Makespan -- a block's schedule length in cycles.
- Latency -- the whole executed path's exact cycle count, from the cycle in which the inputs are accepted to the
  first cycle of `out_valid`.
- Initiation interval (II) -- the cycles between consecutive accepts with `in_valid` and `out_ready` held high. The
  release returns the PC to the accept dwell, where the next transaction is accepted a step later, so the II is the
  latency plus one; the two are reported separately because that relation belongs to the controller, not to the API.
- Firing -- one issue of one drive: the operation, or the fused group of operations of the drive over the same
  operands, that a single issue computes, each member one landing of its output port in a register of its own; a
  pooled firing's members share the issue cycle, the drive and the operator instance.
- Instance -- one physical copy of an operator. The scheduler binds each firing to an instance; the register allocator
  may rebind it. An instance renders its operator's block specialized to the primitives bound to it.
- Specialization -- building an operator's block with exactly the immediates an instance's primitives agree on frozen
  at their values, and, for the CORDIC, without the magnitude where none of them answers it: the block then drops the
  inputs and the hardware those values leave unused, and keeps the timing of every drive it still runs.
- Mux arm -- one input of a register-file multiplexer: a source an operand port's read multiplexer selects among, or
  a writer a register's write select takes. The arm count over all ports and registers is the steering, the
  multiplexer fabric the register allocator minimizes.
- Register price -- the number of mux arms one register is worth to the register allocator (`regalloc_register_price`).
- Seed -- the allocation the register allocator's annealing starts from.
- Orientation -- which of an orientable firing's read ports each operand takes, a firing being orientable where every
  primitive it taps has a mirror answering the same value from the exchanged operands (itself, for a commutative one);
  swapping them costs no hardware and moves each operand between the two ports' multiplexers.
- ZISC -- zero-instruction-set computer: the VLIW microcode-driven sequential FSM that Holoso synthesizes.

## Python API

`synthesize` is the main entry point; it returns an in-memory result and writes nothing to the filesystem unless
explicitly asked. Passing the live object (not a file) is more ergonomic and strictly more capable: it carries the
runtime environment the binding-time front-end needs -- `__globals__`, closure context, and the result of running
`__init__` -- which is what evaluates compile-time tables and follows/inlines imported callables. The object is the
compile root; the boundary ("what to ignore") falls out of reachability + binding-time analysis, not manual
enumeration.

Beside the generated RTL, testbench, numerical model, and report, the result carries the front-end's own intermediate
representation after each of its passes, written as indexed `.fir` documents. The front end's own representation (the
Eel, see Front-end) never survives into HIR, so keeping its canonical text is what makes a front-end decision
reviewable after the fact -- the compiler explaining itself, next to what it produced.

A plain function synthesizes to a stateless module. A stateful module is requested by passing a bound method of a
constructed instance, e.g. `synthesize(filt.update, options)`: the instance's attribute snapshot seeds the reset state,
and its method is the analyzed body; the constructor runs in plain Python, its arguments frozen into the build. An
instance whose class defines `__call__` is that bound method, so the target resolves exactly as a callee does. The
root package re-exports only the supported public API. A future second mode -- several methods sharing one state
behind a runtime selector port -- is deferred.

## Types

Runtime values are only:

- `float` -- one ZKF format, `WEXP`/`WMAN` fixed per build. FPGA-friendly formats usually set WMAN to a multiple of the
  native DSP tile width (commonly 18); e.g. WEXP=8 WMAN=36 for precision, WEXP=6 WMAN=18 for simpler targets.
- `bool` -- 1 bit.
- `int` -- a semantic integer, width-less through the front-end and HIR; its hardware width binds at MIR and below.
  Mixed int/float expressions promote to float, C-style.

The two hardware formats are carried side by side through MIR into LIR. Only the float format and a lower bound on
the integer width (`wint_min`) are configured; the word is raised to the float's width where a float must fit the
same register. Because the chosen word is written into the graph (a shift past it folds to zero, and cascades),
selection derives the width at the widest configured word and again at the narrower one the survivors ask for,
keeping the narrower machine only where its own graph agrees; narrowing can erase work rather than reveal it, so it
is tried once, not iterated.

Integers are signed two's complement and saturate at the extremes rather than wrapping. Saturation is defined
behaviour, the dual of a float overflowing to infinity, so it is not an error flag -- were it one, an if-converted
arm that saturated would raise an error the untaken path never earned. The deliberate exception is `<<`: the raw bit
shift truncates at the word, so `5000 << 3` wraps where `5000 * 8` rails, and a power-of-two multiply is therefore
built as a multiplication, never as a shift. There is no modular or unsigned flavour, so a wrapping
accumulator carries an explicit mask -- which cannot rescue the add it guards, saturation applying first -- and pays
for its carry and sign headroom in the global word width; inferring wrapping/unsigned operations from adjacent
static masks, or checking a mask's modulus against the width its addend needs, are possible future answers.

One wide register holds either family whole: an integer fills it exactly, a float occupies its low bits. Floats pay
in unused flip-flops and slightly wider read muxes, but only where an integer in the same kernel asked for the extra
width; one representation with no edge cases is worth more than the bits it wastes.

Compile-time shapes and aggregate structure are resolved in the front-end and never reach HIR; runtime integers travel
the whole pipeline into every backend.

## Operators

HIR carries pure semantic operations from a HIR-local operator hierarchy; an operation is one operator applied to
operand value IDs. Selected hardware separates what a firing computes from what it runs on. An OPERATOR is one kind of
physical streaming module as configured -- its block, ports, instance budget -- and is the resource-sharing key; it owns
the hardware. Its block, a ZKF operator or one of Holoso's own for integers, gives the timing, the reference arithmetic
and the RTL from one configuration. A PRIMITIVE is what an operation computes -- a signature with one result, bit-exact
reference arithmetic, a rendering -- and a MIR operation is one use of a primitive. A pooled primitive is one result of
one way of driving its operator: it names the operator, the value it gives each IMMEDIATE of the block, and the one
output port it answers. The operator with those values is a DRIVE, one way of activating the block, and the drive's
timing and the operand ports it reads are those of the block an instance running that primitive alone renders, derived
once per primitive. Nothing enumerates the combinations of immediate values, so an operator may have any number of
immediates of any shape, and a combination no primitive uses need not even build. A primitive's signature and timing are
thus read off the block, and its reference arithmetic is an explicit call of the block's own evaluation, while the
wiring follows the ports the primitive and its drive name. This is how one operator serves several primitives, and why
latency is per firing yet statically known. A drive answers several results at once -- a rotation the sine and the
cosine, a vectoring the angle and the magnitude, a subtraction the difference and the order flags, the comparator its
flags beside the min and the max -- so operations of one drive over the same operands are one FIRING, and the
scheduler fuses them however lowering reached them; two members tapping one port land it in two registers. A firing
whose primitives all have a MIRROR -- the primitive of the same drive answering the same value once the two operands
are exchanged, itself for a commutative one, `a < b` for `a > b` -- may read its operands either way round; a min, a
max or a difference has none. A primitive's initiation interval exceeds its latency by at most one, which keeps an
instance's busy window from outliving the block that issued it (see Control flow), and a firing's busy window is its
own. A latency may be zero: an operator with no register stage is combinational, and its firing reads its operands and
commits its result on one step, as an inline primitive does.

Results leave an instance in issue order, so the busy window is the only per-instance constraint. A block of one timing
guarantees it by construction; an operator whose drives differ in timing -- the CORDIC, rotating or vectoring -- holds
one transaction in flight at each of them (initiation interval at least the latency). Only the drives a kernel uses are
held to this: an operator whose unused drives would overlap is no concern of a kernel that never issues them. An
operator with several timings and overlapping transactions is outside the model and would bring its own rule. Whatever
timings a block offers, each primitive has one, its drive's: the compiler schedules, checks and models a firing by that
timing alone and never reads a block's timing per immediate value.

One CORDIC thus serves sin, cos, atan2 and a fused magnitude, one digit-recurrence pipeline a quotient and a square
root, one integer adder sums, differences and comparisons, and one float comparator relations, minima and maxima; a
kernel whose operations contend for one operator asks for more instances.

Hardware that no bound primitive needs is pruned structurally. Which primitives an instance runs is settled only once
register allocation has bound them, so each instance's block is chosen then from the set of primitives bound to it: the
operator's block with every immediate they agree on frozen. An operator with immediates chooses it itself from what the
primitives declare, never from their drive, which is derived from this very choice; every port it keeps, each error port
among them, has its unspecialized shape, since the microcode encodes a kept immediate by that shape and the emitter
wires every error port. A CORDIC that only rotates sheds the vectoring datapath, a divider that only divides sheds the
square root's, and a rounder running one rounding, an adder that only adds or only subtracts and a shifter that shifts
one way hold that immediate inside the module. The CORDIC alone decides one thing more, which no immediate expresses: it
builds the magnitude's product only where a bound primitive answers the magnitude. An immediate the instance's
primitives set to different values stays on its block, driven from a microcode field per firing. ZKF guarantees that a
drive keeps its timing and its arithmetic in every build containing it, so the schedule never depends on the
specialization; the numerical model evaluates each firing on the block its instance renders, so a specialization
computing otherwise departs from the MIR interpreter.

Primitives split structurally into POOLED -- running on operators the scheduler contends for -- and INLINE -- pure
expressions folded into a register write; the split is load-bearing for scheduling and emission. Hardware is never
materialized where a shared firing or a sideband suffices: the relations, the min and the max over one operand pair
share one comparator firing, the relations over a subtracted pair ride the subtraction, a rounding and the integer
conversion of the same rounding share a rounder firing, the quotient and the remainder a divider firing, and
negation/inversion chains fold into consumer sidebands.

Every kind of operator, float or integer, is named by exactly one field of the public options and carries its own knobs
there; the catalogue builds each from the machine's formats on first use, so a configured operator the kernel never
reaches costs nothing and a build whose format is out of an operator's range is only refused if it needs it. Every float
operator is optional, so presence is a semantic choice as well as an area one (`ffma` rounds a spelled fused
multiply-add once where the machine without it rounds the product and the sum, `fdivsqrt` with `filog2` and `fmul_ilog2`
enables the standalone magnitude, the Euclidean norms included); what a kernel cannot reach through the operators it was
given is refused at MIR lowering. An operator serving several operations is configured as one, so division and the
square root arrive together, as a rounding and the float-to-integer conversion do, and the relations with min and max.
An integer operator is never optional, only tuned: the vocabulary is small enough that a kernel using integers needs
essentially all of it.

## Front-end

The front-end is three stages over one representation, the Eel: desugaring, partial evaluation, and HIR emission.
Their charters are disjoint so that special-casing cannot accrete: Python's syntactic breadth is absorbed at one
seam, every semantic decision has exactly one owner, and a construct that does not desugar into the Eel vocabulary
amends that vocabulary rather than patching downstream. The Eel has a canonical printed form, so what each stage did
is inspectable.

Desugaring owns syntax alone -- lexical binding, evaluation order, normalization to one spelling per construct --
knowing no types and evaluating nothing. Rejection is the default, acceptance an enumerated whitelist over the original
source shapes; dead code enjoys no exemption, and the body of an `assert` is the one thing accepted and ignored
wholesale, as under `-O`. Name resolution reproduces CPython's static classification of every name, because the kernel
must mean what it means when the host runs it. A function is the code object it holds: its source is the text that code
object was compiled from, wherever the function's name or a decorator's `__wrapped__` link points, so a wrapper compiles
as the wrapper. The workflow is import, then synthesize: the text is read at synthesis and taken as it stands, so an
edit made in between is neither detected nor worked around. The code object also says which private names CPython
mangled, which it does only inside a class body; those are refused, the rest mean what they spell.

Partial evaluation is the sole semantic owner -- binding time, types, shapes, reachability, unrolling, inlining, and
state: a specializing interpreter producing residual Eel, a pure function over an immutable tree re-run from its inputs
rather than patched in place. Static structure folds here while value arithmetic stays the graph's business per the
fastmath charter: every fold runs the very lowering the hardware runs, and the host is never consulted for a value. The
residual program is scalar and typed; early returns and loop exits lower to real control edges rather than predication,
leaving emission mechanical. Three policies bound the evaluation: the compiler never predicts host failures it is not
itself forced to evaluate (inputs are trusted, and hostile-input hardening is rejected as policy); conservatism may cost
a diagnostic, never a wrong value; and every expansion -- a materialized range, an unrolled trip, an array's leaves, an
inlined call -- draws on one graph-size budget, so an accidental blow-up is a located rejection rather than a hang.
Inlining a library stub is the one exemption, being an operator's lowering rather than structure the program asked for.

Scalars are width-less Bool, Int, and Float; hardware formats bind at MIR and below. Five deviations from Python are
deliberate: mixed int/float expressions promote to float C-style, a power yields float unless its base is an int and
its exponent a compile-time nonnegative int (the float-computing spellings `math.pow` and `np.float_power` convert an
integer base as the host does), booleans take no part in arithmetic, a subclass of `int` other than `bool` -- an
integer enumeration above all -- is the integer `int()` gives (a captured instance is that integer, an annotation naming
the class declares an int, and calling the class converts as `int` does; the class's own methods and operators are never
consulted, so `~` of a flag member answers the integer's way), and `and`/`or` are eager gates evaluating both operands
as combinational logic does, while other conditional positions still branch. A subclass of `float` gets no such
reading: its class may redefine arithmetic the hardware would then compute the plain float's way, so an instance is
refused as a capture and as a reset value alike, numpy's own floats excepted.
One join rule governs every meeting point: Int meeting Float promotes to Float, Bool joins only with Bool, and
aggregates only with identical kind and shape -- for a record, identical class.

Aggregates are one container of three kinds fixed by provenance, not shape: a sequence is immutable structure, an array
the numerical kind carrying elementwise arithmetic and all mutation, and a record an immutable typed bundle fixed by its
class. Arrays and records never exist as hardware aggregates: they are compile-time bookkeeping over scalar wires,
decomposed at the module boundary into indexed and field-path ports, and only scalar leaves reach HIR.

Mutation is admitted only where reference and value semantics cannot be told apart, and rejected with advice
everywhere else, sparing the compiler a heap model and escape analysis. Persistent state is the one mutable
resident; its trees stay disjoint from each other and from everything captured, or a later transaction would write
through an alias the flat state slots cannot represent.

State ownership spans the receiver's whole COMPONENT TREE: every plain instance reachable from the compile root through
attribute chains gets a canonical path, so a kernel object may hold stateful sub-components and any method may write its
own receiver's attributes. Writes resolve by object identity, never by parameter name, so every alias of a component
reads and writes the same slots; a component with state reachable under two distinct tree paths is rejected (naming
would depend on traversal), while back-reference cycles are simply the same object. Whether an attribute is state is
decided before running, from the writes spelled in every method of its component's class that the compiler can read,
reached or not: its reads are then runtime values, so a kernel that needs one as a compile-time constant is refused with
a note naming the write. Only a reached write gives it a register; a method the compiler cannot read contributes
nothing. Only an attribute of an instance dictionary can be state; one held in a `__slots__` slot is storage the kernel
reads like any frozen attribute and never writes, and a component's slot the kernel reads, holding a stateful component
reachable through the tree, is a second path to it.

Interpretation carries state beside the locals, forked and joined at every control meet by the one join rule, so
divergent helper-return state joins like any value, and a callee works on its caller's state and hands it back. Two
provenance guards keep stale reads out where calls can now mutate state mid-statement, both conservative refusals: an
augmented store into persistent state rejects when its right-hand side wrote state (the old-value read would postdate a
write CPython reads before), and an aggregate state handle taken before a call that element-mutates its root rejects at
consumption (a pure rebind keeps old handles valid, exactly as in Python). A residual loop carries the state roots its
region syntactically writes plus whatever reached stores reveal through a driver-level restart -- lean-first, since
carrying an untouched leaf would destroy static folds. A local aggregate of scalars the loop stores into or rebinds is
carried the same way, leaf by leaf, and must meet the back edge as the same object with the same structure: its elements
change, its identity does not.

Calls dispatch on the object identity the callee resolves to (a subclass of `int` resolving to `int`), not its spelled
name. The registry is a table of MEANINGS, each owning the lowerings that implement it, and of the SPELLINGS bound to
them: `*`, `np.multiply` and `operator.mul` are three spellings of one meaning and share its lowerings by identity, so
they cannot drift apart, while spellings whose answers differ are meanings apart (`abs` keeps an integer where
`math.fabs` answers a float). Every subset operator is a spelling too -- of a meaning, or, where rank and shape decide
the answer, of an array composite as `@` is -- and so are the casts, so typing rules live in the meanings and the
interpreter keeps no operator special case. A spelling may name the method through which a record or captured object
answers it before the meaning applies to the answer, as each cast names its own: `int` names `__int__`, `float`
`__float__` and `bool` `__bool__`. Only that method is followed, never the host's fallbacks past it (`__index__`,
`__len__`, the truth of any object), so an object without it is refused. numpy's logical functions take booleans
only, as `and`, `or` and `not` do. A meaning carries typed lowerings, each either a single semantic HIR operator or an
inlined composite, declaring a domain per operand position and optionally a refinement demanding a compile-time value --
of known sign and wholeness, or of one named value where neither tells the lowerings apart (a one-half exponent is the
square root, a small whole one a chain); selection takes the unique most refined lowering every one of whose positions
accepts the operand. An entry of no fixed arity mints its operator for the call's own count, which is what `math.hypot`
is and what the Euclidean norms reach.

An array composite declares no scalar domain, rank and shape deciding its meaning, and it follows numpy's own shape
rules within the ranks the subset has; spellings numpy gives different rules are composites apart, as `np.outer`
flattens its operands where `np.linalg.outer` takes vectors alone, `np.dot` multiplies by a scalar that `@` refuses,
and `flatten` copies where `ravel` derives its result from the array's own storage. Whole-array reductions are static
pairwise trees, log-deep in the operator's latency, and so is the dot product, its terms taken in pairs with one product
of each fused into the other; a dot product of four or more terms therefore needs the adder beside the fused operator.
Where many dot products share one multiplier and no fused operator, the schedule is bound by that multiplier and the
additions above its last product cost a few cycles a fold does not, which more instances relieve. The library spells the
fused multiply-add itself wherever a step adds a product that nothing else reads, and takes the cross product's
differences of two products by Kahan's algorithm; over integers each stays integer arithmetic. Joins along an axis
(concatenation and the stacking spellings) are copying composites over a sequence of parts, promoting the whole result
across the parts' families as numpy's conversion does.

A spelling may map elementwise over arrays of one shape, scalars broadcasting: it does wherever the host maps it over an
array and its answer stays in a family the subset has (an unsigned answer erasing to integer), as the arithmetic
operators and most numpy spellings do and a `math` twin or a predicate does not. One lowering is selected per call and
serves every leaf, so an operand whose value selects the lowering (a power's exponent) must be a scalar. An array
updates in place exactly under an elementwise operator its own family serves. An operator the hardware lacks (a float
difference, an identity) lowers through an inlined stub per leaf, which costs compile time rather than hardware -- the
trade the one-meaning rule is worth. Every stub is ordinary Python in the supported subset, so each is its own numerical
reference.

A JIT dispatcher (numba's) is read through to the Python function it accelerates, as a callee and as the compile
root, and is never state; one declaring types of its own converts rather than accelerates, so it is refused.

The guiding principle for the subset is to follow Python semantics where the hardware can express them, save for the
documented deviations, and otherwise reject rather than silently reinterpret, so kernels stay ordinary executable
Python/numpy, each its own (non-bit-exact) reference on the host. The fastmath charter is not only about floats: a
documented deviation that keeps the compiler simple is preferred to machinery reproducing the host. A construct whose
faithful meaning the hardware cannot express -- a data-dependent exception, for instance -- is rejected; one raised
unconditionally folds into a compile-time diagnostic instead, which is how library stubs self-validate with plain
`raise`. The module boundary is explicitly typed: parameters and the return value require annotations, decomposed to
scalar ports and checked against the inferred result. A record annotation there, or on a record's field, demands its
exact class, which decides the fields; an inlined function's admits a subclass, as Python does. The deprecated aliases
of `typing` (`typing.Tuple` and its kin) are no annotations of the subset.

## HIR

HIR is a real CFG of basic blocks carrying an SSA value DAG: pure semantic operations over floats, booleans, and
integers, phis at merges, and jump/branch/ret terminators. It is target-independent and hardware-unaware, operating
at the level of basic math principles under the fastmath charter. The node vocabulary is explicitly typed per scalar
kind rather than overloading one spelling, which is what let the integer kind arrive alongside the float and boolean
ones without disturbing them. Value sharing respects control flow: an expression is interned only where one value
can legally serve every consumer, so identical expressions in mutually exclusive arms stay distinct. A state slot is
observable only through its read, a public attribute's port being an ordinary output of the live-out, so dead-code
elimination reaches a live-out only through the slot's read: an attribute nothing reads costs no register, and the
computation feeding it goes with it.

A branch the graph itself decides is neither: it is pruned, along with everything only its untaken edge reached, so a
guard the optimizer can settle costs no hardware. The front end decides a condition by evaluating it, never by
algebra over a residual operand, so a condition constant only under a value identity the graph owns (`x*0 == 0`)
survives partial evaluation and is settled here, the branch folding to a single arm and the other never lowered.
Where that leaves the sole exit unreachable the kernel provably never returns, and is refused rather than built into a
module that can never raise `out_valid`. A merge left with one value to merge is that value -- the arm a pruned branch
leaves, or a loop header whose latch only carries the value around, so `acc *= 1.0` in a loop leaves `acc` its initial
value -- and folding it can settle another branch, so the folding shares pruning's loop. What a settled branch leaves
behind is a chain of blocks joined by jumps; a block reached only by a jump from one predecessor is fused into it. Every
block boundary costs the machine a drain, and a block also bounds if-conversion and the sharing of identical
expressions, so an unfused chain costs cycles and operators alike. Fusion takes a block with one predecessor; an empty
merge of several is merge threading's. The front end sends every return site, a lone one included, through a jump to one
exit block and leaves that jump to fusion.

Branch vs. select is the core control-flow decision for the branches that remain. Real branches are the default: only
the taken side executes, the merge is resolved at register allocation with no runtime mux, and an untaken arm can
neither burn cycles nor record a spurious error. `select` (a mux, both inputs live) is reserved for the small, pure,
cheap diamonds that if-conversion collapses into straight-line code so the region pipelines and reuses registers;
conversion is gated on every arm operation being speculatable, since both arms will execute and an untaken arm must
not fire an error sideband.
Running both arms can RAISE the static lower-bound latency while LOWERING the realized per-transaction one, which is
the goal -- the regression guard is realized latency, not the static bound. The conversion budget counts HIR
operations as they stand, including some a later lowering collapses; overcharging costs an arm its conversion and
never a wrong answer, so the budget stays a count of operations present rather than a prediction of what the machine
holds.

Loops with a static trip count unroll fully, below the unroll threshold (`unroll_max_trips`); above it, or with a
runtime trip count, a `for` over `range` becomes a counted back-edge loop: a hidden counter phi, bounds captured by
value, the static step's sign fixing the exit test. Only `for` consults the threshold; a lazy `range` reaching any
other consumer materializes if static and refuses if runtime. A `while` becomes a genuine back-edge loop that fully
drains before iterating, so no overlap crosses a back-edge; its static latency counts the back-edge as not-taken -- a
true lower bound, with the numerical model the authority on realized counts. The `do`-`while` spelling -- a statically
decidable first test -- is peeled, costing microcode and no datapath.

### HIR optimization

Optimization is intentionally very liberal, hardware-agnostic, and bound by the fastmath charter in Direction. The
whole pass sequence runs as one fixpoint rather than as a pipeline, because every pass is another's input, so a
cascade of guards collapses rather than only its first link and no fixed ordering has to be right. What survives is
judged at the HIR-to-MIR boundary, where the graph stops changing: every identity and every guard gets its chance to
erase an expression before it is judged, exactly as the survivor-based charter requires. A conviction reached
through an inlined library composite may name an expression the kernel never spelled; an accepted limitation of the
composites, not of the rule.

Strength reduction speaks all three scalar families with one grammar. Each binary operator also declares its MIRROR, the
operator that means the same with its operands exchanged, so a constant operand settles on the right and a product or
relation by a constant names one node whichever side it was written on; it is declared rather than inferred because the
answer is about bits, `fmin` and `fmax` breaking ties by operand position. Beyond that and the identity and
absorbing elements and the idempotence the operators declare, it states the rules the shared algebra cannot: the
one-sided constant rules of the non-commutative operators, the value-equality and complement folds (under the same
license as `x/x`), negation and complement tracked as involutions so every spelling of a negation names one node and
`-(-x)` costs nothing, and the constant power-of-two rewrites -- the product into a saturating power-of-two scaling, the
quotient into the right shift (exactly the floor division, negative dividends included), the remainder into the
two's-complement mask. No rule may mint a LEFT shift: the machine-word substitution fixpoint (see MIR) is bounded by the
count of left shifts in the graph. A float's absorbed scale never becomes a word -- only its exponent materializes --
and constant scalings compose as exponents rather than as the numbers they multiply to, so a float `x * 2**40` builds at
any width and composing two scalings of one value cannot itself fail; an integer scaling is built as the multiplication
it is, so the word must hold its factor. Two addends scaled by the same constant are one scaling of their sum. A
conversion to an integer converts in the mode of a rounding it reads, and converting back is that rounding. An infinity
test conjoined with a sign test of the same value is the directional classifier it amounts to (`isinf(x) and x > 0` is
`x == inf`), taken where it retires a test nothing else reads.

A constant scaling over a value has one HIR shape: the value itself, an exponent scaling, or a multiplication by a
positive constant with the sign peeled into a negation over it, so `x*3.0` and `x*-3.0` share one multiply. Stacked
scalings compose into one, short of a coefficient no host float names and of a layer another consumer still wants.

A sum whose terms cancel is answered by what is left: a scaling of the single remaining term, or the number the sum
denotes, so `x - 0.999*x` is one multiply and `(x+y)-y` is `x`. Every such answer is taken, since it replaces an
addition with at most one operation whatever else reads the terms. A sum that is a constant multiple of ANOTHER sum is
not answered: it would inherit that sum's rounding error scaled by the factor between them, unbounded where that sum's
terms cancel.

A fused multiply-add is spelled, by the program as `math.fma` or by a library routine on its behalf, a magnitude's
expansion included: no pass fuses a written product with a written sum. Fused where something else reads the product,
the sum would see it unrounded and the other reader rounded, so `if a*b >= c: sqrt(a*b - c)` would take the root of a
negative; fused only where nothing else does, a sum's rounding would depend on what else reads its product. A spelled
one is still the product and the sum it fuses, and every pass that reads either reads it so: a product by a sign or a
power of two leaves the plain sum, exact short of the format's rails, and a zero addend the product; a constant factor
composes with the scalings under it and stays fused, and a sum cancels across it. What these reduce to a plain product
or sum is no longer fused, and the rest stays one fused operation. Between two unknowns the product is not a value of
the graph, so nothing cancels against it: `fma(a, b, -(a*b))` keeps the rounding error it was written to extract.

Reciprocal sharing adopts a value on behalf of another rather than rewriting one in place: one reciprocal serves
every division by a divisor that already has one. Being the only rewrite a value about to die can mislead, it waits
for the reducing round to settle before it looks at the graph, and shares within a block only, which is the dominance
the builder's own interning already establishes. The sum answers run there too: their coefficient rounds an exact
ratio once, and rounded over a sum the round has not finished exposing it cancels away what the settled sum still
carries.

## MIR

MIR owns the whole boundary: it optimizes the front end's HIR, judges what survives, and only then selects hardware.
Optimization is not the caller's to run, because the judgement must see the last graph and no earlier one.

It is also where what the machine knows is written back INTO HIR -- the direction the layering permits: nothing in HIR
may ASK a format, but the machine may TELL HIR, since a fact answered only at selection would be stranded past every
fold it could have enabled. The trigonometric cores count angles in turns, so the radian operators are restated over a
turn-native vocabulary with an explicit conversion, ahead of the optimizer, letting a kernel whose phase is already in
turns have its own scaling meet that conversion and cancel. A fused multiply-add on a machine without `ffma` is restated
there too, as the product and the sum, each rounding on its own. The machine word is told from inside the fixpoint,
since only a fold can reveal a shift count. A magnitude no adjacent atan2 will carry is told its format's exponent range
and expanded into `2^-k*sqrt(sum((x_i*2^k)^2))`, the scale taken at the top of what the range allows. Being exact it
cannot overflow the dominant square, and it keeps the smaller legs wherever the significand is no wider than the
exponent range affords, which the written sum of squares never does. The squares are summed through fused multiply-adds.
The scale is bounded both ways -- the dominant square must stay normal and the sum must stay finite -- and a format
leaving no room between them is refused. The upper bound moves with the arity, n scaled squares accumulating `ceil(log2
n)` binades where two accumulate one, so a format serving a pair can refuse a longer vector. Only a pair fuses with an
atan2, which is what its magnitude port carries; expansion and fusion settle together, since expanding one magnitude can
cancel an expression and delete the atan2 another was to fuse with. The float format is told last, once nothing more
will move: a multiplication by a constant the format cannot hold splits into one by its significand and one by its
exponent, so a kernel is not refused over a number the optimizer minted and it never wrote; told any earlier, the
optimizer would compose the pair straight back. In a fused multiply-add the exponent moves onto the other factor, exact
short of the format's rails, and the product by the significand stays fused. A scale past the format's own exponent span
is left to be refused. What may be told is bounded by the same unboundedness that motivates it: a rule qualifies only if
its answer is independent of every operand, since a later round can reveal one as a constant no word holds -- a left
shift past the word is zero whatever it shifts, while the right shift's sign fill holds only for a value the word
already holds, so that clamp stays at lowering.

HIR-to-MIR lowering selects concrete hardware, one lowerer per scalar family, each owning the operations whose RESULT is
its own. Every operand, output wire and phi arm folds its own family's sideband chain into its conditioner -- a
negation/absolute-value chain into a float's sign control, a NOT chain into a boolean's inversion, nothing for an
integer -- except onto an operand its primitive declares UNCONDITIONED, where the builder drops the chain outright
rather than folding it, for EVERY producer of MIR operations and not the lowering alone, since a transform no result can
observe would otherwise buy a second firing for one answer. Multiply-by-power-of-two selects the `fmul_ilog2` scaler,
its exponent an ordinary integer operand; and every rounding is one drive of a shared operator, the float-to-integer
conversion being the integer result of that same drive. Which operators a build demands therefore follows the
optimized graph rather than the source's spelling, so a kernel can be refused for want of an operator it never wrote.
The integer lowerer settles a constant shift count itself, a right shift past the word being the sign fill, while a
runtime count takes the shifter, its direction selected per firing.

Some lowerings are context-sensitive, depending on the nearby operations -- min/max in one comparator transaction,
sin and cos of one angle computed by one CORDIC rotation, a rounding and its integer conversion in one rounder
transaction, a comparison on the flags of an operation that already orders the same two operands (an integer
subtraction, a float min or max, or an earlier comparison of the pair, `b < a` riding `a < b` as its mirror) -- matched
at MIR because this is the first layer aware of hardware semantics;
operations selected onto one transaction become a single firing when the LIR is built.
A boolean value's polarity is settled once selection has seen all of its readers, since inverting is free on either
side of a register except on a merge arm, where a read through an inversion is a copy into the merged register. A
relation and its complement over the same operands in one block (`a < b` beside `a >= b`) are one flag of one firing,
so they become one value held in one register, the complement read through an inversion; then a value every reader
would invert lands inverted at its producer instead, each reader reading it plain, while a value read both ways, or
by a branch (which reads its condition plain, taking the other target for a NOT), keeps the polarity the kernel
spelled. A merge arm such a value cannot coalesce into may still take it at its producer, as a second landing (see
Control flow).
Some semantic operators lower into combinations of primitives depending on availability and context
(e.g. a two-legged magnitude via the CORDIC's vectoring).

The CFG is scheduled per block and register-allocated over the whole CFG, the allocator splitting the nodes between the
wide data bank and the boolean bank structurally, on scalar width, so the wide bank is neutral storage rather than a
float family, and a float and an integer share it with neither privileged.

## LIR

LIR is the scheduled, bound, register-allocated microprogram. Its resources are the bound operator instances, the float
format, the storage banks (a wide data register file and a separate 1-bit boolean bank), a wide constant pool shared by
both families, and the typed input loads and output wires. The pool interns constants by their typed encoded machine
value -- a float by its encoded magnitude, the sign riding the consumer's free sideband, an integer by its whole word
-- so encoding-equal float literals share one word and the two families cannot collide. Each wide carrier
names its own scalar family (a state slot's reset snapshot is an encoded value of the slot's family), so the port
metadata the RTL and the numerical model share never assumes one. LIR names its carriers after the bank that holds them,
being the physical binding layer, and types a carrier's folded conditioner by what the bank may hold: a float port folds
a sign into the free `fsgnop` sideband and a boolean port an inversion, but an integer port folds nothing, since
two's-complement negation is not free in fabric. A primitive that reads no sign bit on any output -- the exponent
extractor, the finiteness and zero tests -- declares the operand UNCONDITIONED and then admits only the identity
conditioner; whether a port has the sideband is decided by its type alone, so every float operand port has one, driven
with the identity by such a firing. A wide result is never conditioned at its producer: its sign folds into whatever
reads it. A boolean result may carry an inversion, folded into its register write. LIR exposes a minimal API plus
shared analysis helpers (per-cycle grouping, liveness, read/writer sets) so backends do not each re-derive them.

Storage is a sparse register file synthesized per kernel: each operand's read mux spans only the sources it reads,
each register's write mux only the sources it takes (see Backend for the encoding). A CPU-conventional full-reach
crossbar was tried first and abandoned -- its read/write port multiplexors imposed untenable timing.

### Scheduling

The LIR scheduler runs software-pipelined list scheduling over each block. Operator latencies are fully static and
data-independent -- a latency may depend on the firing's immediate, but the immediate is microcode, not data -- so the
whole schedule is computed at compile time and the backend just replays it with a cycle counter -- no scoreboard. The
latency model is load-bearing, not advisory: the backend commits each result at `issue + latency` without watching
`out_valid`, and a primitive's latency is the timing of the block an instance running it alone renders, which the block
the RTL is rendered from keeps, as ZKF guarantees, so the two cannot drift. An inaccurate latency is a correctness bug.

Each op issues on the earliest cycle its operands are ready and a free instance exists, with no barrier. The
commit-to-issue spacing a dependence requires is one read-first edge for every producer and consumer, from a single
cycle-accurate timing model built from two named quantities (a global fetch lag and the read-first edge): every result
-- pooled or inline, on either bank -- writes the register array combinationally and becomes readable a fixed
fetch-lag-plus-read-first edge after its commit, and every operand is read a fetch lag after its issue, by a pooled
firing and an inline statement alike (per-result writeback and read-address latches were tried and dropped:
inconsistent across result classes and needlessly delaying short installs).
Because the banks and the pooled/inline classes are uniform instances of one model rather than hand-coded cases,
boolean-logic and cast chains schedule back-to-back. Ready ops issue in critical-path order onto free instances, pooled
by operator (equal-by-value), whichever of its primitives they run; the budget is the operator's own `instances` option,
a cap rather than a count -- only the copies the schedule binds are emitted -- and co-issues beyond it serialize. The
scheduler's first-free binding of a firing to an instance is only a seed: the register allocator rebinds firings among
the realized instances without changing an issue cycle or the instance count.

Read-first plus the +1 edge, not write-through forwarding, is a deliberate trade: forwarding would erase the +1 but its
muxes grow with the product of the read-port and write-port counts -- unsustainable -- while the +1 hides under
pipelined overlap.

### Register allocation

Register allocation is reach-aware over the whole CFG: whether two values may share a register is decided on a
hardware-frame interference graph from per-block liveness, two values interfering when their residences overlap under
the read-first rule. Path-awareness is free: the two arms of an `if` are live in no common block, so their temporaries
reuse the same registers, keeping a heavily-branched kernel to a handful of wide registers. The objective is the emitted
mux arm count plus the register price times the register count: the steering is the FPGA cost that matters, not the
flip-flop count, and there is no spilling to memory. Three decisions share that objective and one search: a value's
register, an orientable firing's orientation (after Chen & Cong), and a firing's instance where its operator has
several. The search is simulated annealing from the seed, deterministic and with incremental cost updates, finished by a
local-improvement descent, so the result is never worse than the seed. The boolean bank is allocated first, since a wide
inline result names the boolean register it reads.

Phi-arm coalescing eliminates most install copies: before coloring, each phi and its register-backed, identity-arm
predecessors merge by union-find whenever the two sides do not interfere, so the arm value flows straight into the
merged register with no copy (a diamond's mutually-exclusive arms do not interfere, so they usually coalesce away).
The pass is pure post-schedule register reassignment -- values never change, though the surviving copy set decides
which tail installs pay a terminator cycle, so PC layout and cycle counts may shift with it.

Persistent state slots. Both banks commit state in place: a live-out is written directly into its slot register,
read-first, so a same-frame self-update (an accumulator) reads the old value and writes the new one with no copy; an
update whose "unchanged" arm is the slot live-in coalesces onto the slot through the same union-find. When it cannot
commit in place (a genuine overlap, a folded sign, a chained copy `self.a = self.b`), the live-out keeps its own
register and is installed by a copy -- an ordinary PC-gated copy in the return block as early as the old live-in is
read, otherwise a handshake-gated write at the output boundary, sampled at the exit like an output; of two slots ending
on one value, one holds it and the other copies from its register at the boundary. The early copy is taken only from a
result the return block schedules or an input: a source's availability alone does not make the copy cheaper than the
boundary write, so the domain stays conservative. Which of the three a slot gets is one explicit decision of the
allocator, and the handshake-gated writes are enumerated once.

### Control flow

`branch` is the real control transfer: the PC jumps, untaken ops never run, and the latency is whatever the executed
path costs.

A block's terminator offset is the latest cycle a value still lands in its frame -- it must cover every landing the
block does not forward to a successor, tail installs included. An install's source is classified exactly: a source
scheduled in the block commits locally, and only the block's own last-committing work pushes the install (and the drain)
one step past the work makespan; a source arriving as an in-flight spill read-gates the install at its landing without a
push; and everything else -- constants, inputs, state reads, phis, and foreign results that have already landed -- is
settled at entry, so the install fires at the makespan, read-first at the boundary. A source register that a sibling
install writes is always settled, hence read strictly before any sibling's write lands -- the invariant that keeps
cross-referencing loop-carried phis (a swap) correct. Cross-block software pipelining then shrinks the terminator offset
down to the issue-side envelope -- the latest PC at which the block still drives a control word -- whenever the block
carries no installs and every successor is single-predecessor, so a spill cannot reach a wrong path: in-flight results
land past the terminator in the uniquely-reached successor frame, which inherits each spilled value's landing cycle;
since no operator stays busy more than one step past the control word that writes its result, no instance is still busy
when the successor frame begins. A multi-predecessor successor (merge, loop header) never receives a spill, so the carry
converges in one reverse-postorder pass and no overlap crosses a back-edge.

An arm block holding nothing but phi-arm installs costs its path a whole frame, so the build may thread it out: its
sole predecessor branches straight into the merge and installs the arms at its own tail, on every edge out of it. That
is sound only on a forward edge -- the merge then does not dominate the predecessor, so no use of a merge phi is
reachable from it except through the merge -- and a latch arm keeps its block. Threading can cost elsewhere: a
predecessor that must now drain where it overlapped, or a merge phi whose register must now avoid what the
predecessor leaves live toward its other arms and so no longer takes another arm's value in place.

An arm that cannot coalesce -- its value outlives the merge, or another value holds the merged register -- installs by
a copy, and where that copy costs its path a frame the value can instead land in the merged register at its producer, a
second landing of the same firing's port carrying the arm's inversion. A float arm's sign is never written at a
producer, so that copy stays; and a landing that leaves the copy in place, which a later rewrite can do to an earlier
one, is given up, since it would only add a write.

Both rewrites are trialed on the converged install fixpoint, cheap next to the coloring, a path being the sum of its
blocks' PC spans: a rewrite is kept where it shortens some block and lengthens none. The registers, mux arms and
operator instances (within each operator's configured count) it may cost are not weighed against the cycles.

### DEFERRED

Aggressive cross-block overlap: letting the write-opcode words spill past the terminator too would shave the
remaining per-block tail, but needs the commit-side control fields replicated into every successor arm (policed by
the single-writer microcode validator already in place); overlap also stays off across any multi-predecessor edge.

The HIR merge-threading pass, which folds an empty pass-through merge block into its predecessors' jumps, leaves two
cases a real branch: an empty `else`-arm block, whose phi-arm copies the LIR build threads out where that costs no
path a cycle (see Control flow), and a merge phi read outside a successor phi arm (which would need rematerialization
as a self-referential loop-header phi -- unproven against the emitter, not worth the niche benefit). An arm behind a
predecessor that overlaps keeps its frame: threading it would make the predecessor drain into the merge, trading
latency between the paths.

## Backend (VLIW/ZISC)

The Verilog backend is mechanical from LIR: an inline flop bank plus the 1-bit boolean bank (either emitted only when
used), one module per operator instance, one continuous assignment per pooled constant, and a microcode-ROM controller
-- one pre-decoded VLIW control word per step, written as a synchronous `case` over the fetch PC. That
`case`-over-address is the inferable-ROM form every synthesis tool recognizes and maps to an appropriate ROM (LUT logic
or block RAM), unlike the array-plus-`initial` form, which some tools flatten to logic and others force into a slow
block RAM even when tiny; it occupies its own clocked block, the sole sanctioned second `always @(posedge clk)`, since
that dedicated form is what triggers the inference. The RTL stays tool-neutral: synthesis attributes, such as a mapping
attribute on the ROM read register or a keep on a net a synthesizer must not restructure, are given in the options,
and the synthesis flows supply their own. The ROM is read through a short multi-stage fetch
(PC latch, ROM read register, routing register) so the controller is short register-to-register paths rather than a wide
combinational cone; the fetch leads the executing step, which under static scheduling only adds to the latency. For
the same reason `in_ready` is a register the sequencer sets beside the next PC, so the input loads' wide write-enable
fanout starts at a flip-flop rather than behind a PC decode.

The PC holds only at the two I/O boundaries; bubble steps carry an explicit NOP, and while the PC dwells, `transacting`
(high only while a transaction is in flight) forces every operator's `in_valid` and every register's write opcode to the
inert NOP code, so the idle re-fetch commits nothing and the entry word can carry real work.

Value routing is uniform across two dual endpoints: a per-operand READ opcode selects that port's source, and a
per-register WRITE opcode selects that register's next value (code 0 == NOP hold). An operator output, an inline
expression, and a phi-arm/constant/state move are all just sources one write opcode picks, so outside the two I/O
boundaries the PC gates no datapath read or write -- that is left to control flow alone. A control field constant
across the whole program is driven by a constant net and lifted out of the ROM so synthesis prunes what it feeds; the
Python ROM packer and the module's bit-slice offsets are produced together so they cannot drift. An instance is
likewise emitted for what its firings use: it connects the ports of its own block (see Operators), each of whose
operand ports some firing reads.

Sparse storage. Each operand's read mux is a `case` over its read codebook (the registers it reads plus each distinct
constant it reads) and each register's write a `case` over its write codebook, both indexed by the endpoint's dense
opcode. The `case` form deliberately avoids an indexed part-select into a packed gather bus, whose variable offset is
a multiply that, at a non-power-of-two word width, makes Lattice Diamond's LSE infer a DSP per operand; a `case` has
no offset arithmetic and measures smaller and faster on every flow. A single-source read port drives its lone source
directly with no opcode field; every opcode is sized to its own codebook, never the file-wide index, so the ROM word
stays narrow. Constant operands are static `const_N` nets the read opcode selects, never stored in the ROM word.

Errors are non-fatal and informative: each surviving error-bearing operator's flags (`div0`, `domain_error`, ...) OR
into a global `err` gated by that instance's commit window (a step on which some register's write opcode selects
that instance's output), and an `err_pc` latch records the executing step of the last error (reset at every accept).
Step 0 doubles as "no error", and only a combinational firing can commit on it, so an operator with an error output has
a register stage under every primitive.

Reset covers the control registers and the persistent state registers: the reset arm loads each state register with
its snapshot, the non-reset arm applies its opcode-selected update and boundary install (a handshake-gated arm at
`out_valid && out_ready`, outside the microcode), and the two are segregated as the arms of one `rst` condition. The
fetch registers are reset-unconditional, so they pack into the BRAM output register and settle to the first word
under reset; the rest of the datapath likewise stays out of the reset cone.

The operator modules are private to the kernel, named after it and their configuration, so several kernels coexist in
one design; they are converted without register initializers, so a constant input folds away in synthesis. The control
word and datapath skeleton are the only ZISC-specific part -- LIR itself is controller-agnostic.

### Numerical model

The numerical model gives bit-exact, cycle-exact emulation of the emitted HDL without HDL emission or simulation, so the
synthesis logic can be verified through LIR during heavy refactors: bit-exact because it evaluates every pooled firing
on the block its instance renders (ZKF's bit-exact reference for floats, Holoso's integer blocks), cycle-exact because
it mirrors the RTL's fetch PC, register files, and sequencer. It splits into a serializable handle
carrying only the LIR (kept private, so the LIR never enters the public API) -- the artifact a generated testbench
embeds -- and a runtime machine elaborated from it. Both expose the kernel's logical signature as read-only metadata
(each port a logical name paired with a scalar type), so a driver decides a port's encoding by matching its type.

A tick advances exactly one `posedge clk` with the same sequencer the Verilog emits (out_valid, in_ready, terminator
redirect, back-pressure); the error sidebands are outside its scope. The only mutable state beyond the register files
is a small in-flight buffer
standing in for the operator pipeline: a result is computed when its operands are sampled but written only at its
landing PC, exactly as the hardware does, so it stays correct when blocks overlap and runs an arbitrarily deep loop
in bounded memory.

Saturation is invisible in the numerical model, which is where the wrong answers appear first: an accumulator that
clamps instead of wrapping surfaces only as wrong numbers, with nothing naming the operation that clamped. A
model-level saturation flag, or an opt-in assertion, would name that defect immediately -- worthwhile for a datapath
whose headline property is saturation.

Generated RTL testbenches (Cocotb today) run the RTL simulator in cycle-by-cycle lockstep with the elaborated model,
asserting each cycle that `out_valid` agrees (the data-dependent latency check) and that the output bits match when
valid, back-pressure included; end-to-end verification of the original Python against the model is left to the user.
The cosimulation is structurally blind to one miscompile class: a scheduling, binding, regalloc, or overlap fault in
the LIR is shared by both sides, so a wrong-but-consistent LIR passes. A schedule-independent oracle closes the gap:
a MIR interpreter evaluates the unscheduled MIR dataflow directly through the primitives' own bit-exact reference
arithmetic, deliberately importing nothing from the LIR, so the differential `interpreter == model` isolates exactly the
LIR layer. The front-end is bracketed the same way from above: a differential oracle runs the original kernel under
CPython against a host-precision evaluator of the unoptimized HIR, before optimization so fastmath rewrites cannot muddy
the verdict; because the eager gates evaluate operands CPython may skip, a value that names no number is carried as
poison and convicts only when it reaches an observable sink -- an output, a branch condition, a state live-out
(conservatively: the evaluated graph is unoptimized, and a slot nothing reads is pruned only later).

The generated bench asserts `err_pc == 0` on every vector, so a transaction whose defined answer includes an
asserted error sideband -- an input-fed `x // 0`, a float division by zero -- cannot be cosimulated end to end;
that behavior is covered by the operators' own simulations and the model instead. Letting an explicit vector declare its
expected `err_pc` would close this for both families. The bench also caps a transaction at 2^20 cycles, so a valid
loop that legitimately runs longer -- an input-fed counter, a counted loop over a huge static range -- is reported
as a runaway; the numerical model carries its own, far higher ceiling.

The HTML report must give humans an EXACT representation of the generated core behavior -- the tool for understanding
and debugging what the compiler did -- not a simplified or approximated view. Only its residence tint is static:
liveness over CFG paths, which correlated branches may over-tint, never under-tint.

## Fabric-area exploration

The synthesized fabric is dominated by the per-operand read multiplexers: on a register-pressure-heavy kernel (an EKF
update) they are roughly 60-65% of the LUTs. The read-set sizes sit close to the interference floor -- the values a
port reads are largely simultaneously live -- so the muxes encode real liveness rather than allocation slack, which
bounds most levers; what slack remains is the annealer's. Results below were measured end-to-end across
Yosys+nextpnr-ECP5, Lattice Diamond, and Vivado, and are recorded so the dead ends are not re-explored.

Adopted (lossless, f_max-neutral):

- Read and write muxes as a `case` over the endpoint's dense opcode rather than an indexed part-select into a packed
  gather bus, or the nested-ternary const-pool selector it replaced: smallest and fastest of the encodings tried.
  Nested-ternary muxes are catastrophic.
- One annealer over registers, operand orientation and instance binding (see Register allocation), in
  place of a greedy coloring whose annealed refinement was inert plus an exact port-assignment MILP: a few percent
  LUT on the EKF under Vivado at no latency cost, the orientation move matching the MILP's result. Based on Chen & Cong.
- The microcode ROM in block RAM on Vivado, through the flow's ROM attribute: without `rom_style = "block"` on
  the ROM read register Vivado keeps the `case` ROM in LUT logic, 5-10 percent of a machine. An initialized-array ROM
  was tried first and rejected: Yosys then forces every ROM into a block RAM whose clock-to-out caps the short
  kernels, and Diamond places worse; the `case` form leaves both untouched, so the attribute belongs to the flow.
- A per-register write opcode and a grouped input load: read/write symmetry that folds every write-enable,
  write-address, const-pool selector, and boolean inversion into one tiny opcode, at modest ROM cost.
- Explicit don't-care fill of a float write's WREG-WFLT high bits (`{{(WREG-WFLT){1'bx}}, value}`, float views
  narrowed to WFLT), keyed on the write arm's scalar family and engaged only when the integer format widens the
  register file past the float. Only Diamond LSE rewards it, but decisively (about -3% LUT flow-total and f_max up
  on every gapped row, growing with the gap); Vivado and Yosys sweep the dead bits under either spelling. X-filling
  the constant pool was measured null (a constant's high bits are dead at every use) and skipped.

Resource sharing in Lattice Diamond's LSE synthesizer, which folds mutually exclusive arithmetic onto one adder behind
operand multiplexers, is adopted at a price that a keep attribute (see Backend) contains. LSE maps a ROM into block RAM
only with sharing enabled, whatever the coding form or attribute, and then needs no ROM-style setting. Without sharing
the exp2/log2 lookup tables stay in LUT logic, which at a 36-bit significand is many times the whole machine.
The microcode ROM moves to block RAM too, saving its LUTs;
a path from it into an operator then calls for that operator's input stage. The price is the longer path through each
shared adder, and a keep pins the nets where that lost closures: the integer divider's floor correction (100 MHz
without the keep against 115 with it, at 44 bits).

The register price. The allocator trades registers for mux arms at `regalloc_register_price` (2.0), and across the
example kernels the trades go both ways: the EKF kernels spend registers to remove arms, foc and imu_fusion spend arms
to remove registers. Across the synthesis matrix the price acts as a step at one arm per register, where the trade
turns free: at or below it the allocator splits write selects into single-writer registers, about 1.5 percent of LUTs
for as many flip-flops, with f_max gains confined to small kernels far above target and Diamond closures lost; above
it nothing moves. The price stays 2.0.

Operator replication (`instances`) trades area for latency and pays in mux arms; it is not an area loss: a second
multiplier shortens the EKF transaction for a few more LUTs under the annealer's binding.

Pinning the microcode ROM under LSE resource sharing was measured null. Over ten kernels, leaving the ROM in block RAM,
forcing it into logic through its attribute (which LSE honors only in part) and marking its routing register to be
preserved (retiming moves it regardless) came within one percent of each other in geometric-mean f_max. Only the first
saves the LUTs, so nothing is pinned.

Place-and-route noise bounds such comparisons. A one-LUT netlist difference -- a keep on a single net of the
scaler -- moved an unrelated kernel's f_max by 8 percent, and any perturbation reshuffles a design within a few percent
of its target that much either way. A single on/off pair therefore attributes nothing smaller than the 15-40 percent the
real sharing regressions show, and a keep is adopted only where it holds at two widths.

Explored and rejected for register-pressure-bound kernels:

- LUTRAM register file: a multi-write workload needs a live-value table costing as many LUTs as the FF+mux it
  replaces; banking helps only when access sets partition cleanly.
- Register-file size cap via pressure-limited scheduling: the register count floors at peak liveness, so it trades large
  latency and f_max for a couple percent.
- FMA fusion as an area reduction: it raises read-operand traffic (a wider read port), enlarging total mux area
  despite fewer ops. The fused operator is a numerical feature (single- vs double-rounding), so a pressure-bound
  kernel should leave `ffma` unconfigured.
- Operand collectors (copy/move ops off the worst-reach ports): a copy relocates fan-in rather than removing it -- a
  net gain needs a value moved onto a co-reachable but not co-live target, which the interference floor denies, and
  copies on the shared operator also cost cycles.
- Allocator variants that lost to the one annealer: an exact post-coloring rebind (minutes per kernel for a few
  arms), exact joint solving (does not scale), a hard write-select cap and a register price that rises during the
  annealing (the fixed price does their job), and alternating exact rebind with recoloring (subsumed by the joint
  moves).
- A nonlinear mux cost, fabric-matched (a LUT6 staircase, measured per-flow mux area) or not: no f_max gain beyond
  annealer re-seeding noise, mostly more area; the measured tables' gains came from the cheaper register they imply.

Latency-for-area trades (set aside -- latency is a real cost and the area gain did not justify it):

- Distributed/banked register file with scheduled inter-bank copies (Cong's RDR): banking narrows each port's mux but
  serializes the schedule. On the EKF, whose muxes are already at the interference floor, not worthwhile.
- Shared read bus / vertical microcode (one operator per cycle, two shared operand buses): a modest total-LUT saving
  for a large latency cost, f_max-safe -- not pursued.

## References

- L. Chen, J. Cong. Register Binding and Port Assignment for Multiplexer Optimization. ASP-DAC 2004. Basis for the
  allocator's orientation move (operand port assignment).
- J. Cong, Y. Fan, et al. Architecture and Synthesis for Multi-Cycle Communication (the Regular Distributed Register
  microarchitecture). ISPD 2003. Banking plus scheduled inter-bank copies.
- A. Terechko, et al. Inter-cluster Communication Models for Clustered VLIW Processors. HPCA 2003. Producer-side
  placement preferred over after-the-fact copies.
- M. Gebhart, et al. A Compile-Time Managed Multi-Level Register File Hierarchy. MICRO 2011; S. Asghari Esfeden, et al.
  CORF: Coalescing Operand Register File for GPUs. ASPLOS 2019. Compiler-staged operand near-files (target access
  energy).
- A. W. Appel, K. J. Supowit. Generalizations of the Sethi-Ullman algorithm for register allocation, 1987. Why a copy
  relocates steering cost unless it collapses a fan-in cone.
- AMD UG949, Vivado Design Methodology, "When and Where to Use a Reset." Intel Hyperflex Architecture Handbook,
  "Synchronous Resets Summary" and "Reset Strategies."
