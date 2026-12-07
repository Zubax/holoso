# Holoso -- simple high-level synthesis of Python into Verilog for numerical code

Holoso converts a small subset of Python functions and expressions into synthesizable and verifiable Verilog.
Read the `README.md` and `DESIGN.md`.

Whenever introducing nontrivial changes, update `DESIGN.md` as well to keep it fully up-to-date and non-conflicting
with the implementation. However, do not attempt to capture minor implementation minutiae there, keep it high-level.

Do not commit anything unless asked explicitly to do so.
Never alter the git staging index unless asked; it is often used for manual partial progress tracking by humans.

When (sub)agents fail or get stuck, e.g. due to a connection error or a transient environment error,
retry them until success.

## Conventions

Given a trade-off between performance and simplicity, always choose simplicity.
Clear designs are easier to verify, maintain, and refactor, and they are more likely to be correct.

Optimal or refuse: Holoso builds the optimal kernel for the given configuration -- no wasted fabric, no wasted cycles,
no padding cycles -- with the simplest compiler design, or it raises, naming the option and the reason.
Any workaround that makes a bad configuration build to avoid a refusal (masking or shedding stages, clamping counts,
padding cycles, falling back to a less specific build) is an anti-goal.

Do not write any comments or docs unless they add something that is impossible to infer from the source code,
such as design rationale, high-level context, non-obvious implications, etc.
Comments that describe what the code does or restate what is inferrable from the type system are strictly prohibited.
The best comment is no comment.

When a piece of document or a comment must be written, do not use jargon or abbreviations that are not widely known.
Always use precise terminology and be sure to explicitly introduce each concept before using it.

### Reset strategy

Use synchronous active-high reset for stream control only: validity flags, state-machine state, and other control
registers that define whether an output transaction is meaningful.
Avoid resetting pure datapath registers whose contents are ignored while their associated valid flag is deasserted.
This keeps high-fanout reset nets out of wide payload cones, reduces control-set pressure,
and gives synthesis/place-and-route more freedom to retime and optimize pipeline registers.

Do not write the datapath assignment only in the reset-else branch, as it still makes data depend on reset because
the register is held during reset. A better strategy is to make datapath manipulation reset-unconditional
and only keep the control signals under reset/else.

References:

- AMD UG949, "When and Where to Use a Reset":
  <https://docs.amd.com/r/en-US/ug949-vivado-design-methodology/When-and-Where-to-Use-a-Reset>
- Intel Hyperflex Architecture High-Performance Design Handbook, "Synchronous Resets Summary":
  <https://docs.altera.com/r/docs/683353/25.1.1/hyperflex-architecture-high-performance-design-handbook/synchronous-resets-summary?contentId=vgtR8yUs_Z5DH0ApHJFiTQ>
- Intel Hyperflex Architecture High-Performance Design Handbook, "Reset Strategies":
  <https://docs.altera.com/r/docs/683353/25.1.1/hyperflex-architecture-high-performance-design-handbook/reset-strategies?contentId=gzd92HdsL40qZGHurB0ezg>

### Python

Follow PEP8 with one exception: the maximum line length is 120 columns. This is already configured in Black.

Use strongly typed primitives. Instead of int constants, prefer enums; instead of dicts, prefer dataclasses;
instead of existence/vaidity flags, prefer optional type or unions, etc.

If a design calls for a leaky abstraction, discard it and redesign from scratch, even if it involves breaking changes.
This means that even implementing a seemingly minor change may warrant a deep refactor if the change doesn't fit
cleanly into the existing architecture.
An acceptable design will not involve special-casing. Do not bypass existing abstractions to get the job done.
Work will not be accepted unless architected cleanly.

When editing code, do not ever leave any compatibility shims behind. Always do a clean break with bridges burned.
API compatibility is not a concern.

Do not use `from __future__ import annotations`.
Prefer `list` over `tuple[X, ...]` for homogeneous sequences (unless immutability is required).
Do not use `Protocol`, prefer `ABC`/`@abstractmethod` instead for interfaces and abstract base classes.
Prefer explicit `from X import Y as Y` instead of using `__all__` in `__init__.py` files.

Public APIs can only include items that are required to use the API and nothing else.
All non-public items are hidden in underscore-prefixed submodules.
Minimize the public API surface.

Importing anything from a package or subpackage is only allowed as long as it doesn't involve referencing
underscore-prefixed names. Exceptions apply for importing from parent modules with the dot notation, and for unit tests.
Accessing underscore-prefixed names from outside a class (or its descendants) is not allowed;
all externally accessible entities must be non-underscore-prefixed.

For invariant checking use plain `assert` statements copiously; usually any nontrivial function should contain at
least a few. Their disappearance under `-O` is intentional.
The assertion description string is only useful in nonobvious cases;
do not spell out what is clear from the asserted expression.
Do not define functions or methods that only exist for the sake of assertion checking; that is done locally instead.

Avoid files longer than about ~2000 lines (this is a soft limit).
If a file grows beyond that, consider refactoring into smaller modules.

Docstrings must be written in Markdown with minimal formatting. ReST syntax is not allowed.
Optimize for readability in source form, not for rendered form.

If a docstring comment doesn't fit on one line, add an initial line break like this:

```python
"""
This is a very long
comment string.
"""
```

Instead of this:

```python
"""This is a very long
comment string.
"""
```

It is encouraged to use rich formatting and emojis in the output of command-line utilities.

### Amaranth

Amaranth code uses canonical public API only: no private names,
and nothing that depends on an Amaranth or Yosys version or on how they print.

### Constructed Verilog output

These rules apply to the Verilog Holoso writes as text: the kernel module.
The operator modules generated from HCL/FHDL are exempt.

Verilog style: 4-space indentation, uppercase `parameter`/`localparam`. Keep line length at or below 120 columns.

In synthesizable code, prefer `case` statements over nested ternary operators unless there are contraindications.

It is best to avoid a large number of named nets that are only used once; this does not help readability.

Leave unused module outputs unconnected, like `.out_foo()`, instead of creating unused wires.

It is best to keep at most one `always @(posedge clk)` per module, unless there are strong reasons to do otherwise.

The same register can be assigned multiple times only as long as the assignments reside in different branches that
cannot be active at the same time and are explicitly segregated with a single condition that is explicit to the
synthesizer. For example:

```verilog
reg [31:0] foo;
// COMPLIANT:
if (a) foo <= bar;
else   foo <= baz;
// BANNED even if it is known that a and b are mutually exclusive:
if (a) foo <= bar;
if (b) foo <= baz;
```

### Other

When altering code behavior, do not comment on the changes; e.g., avoid constructs like "this used to be such and such"
or "this is done like this -- no longer like so". Document only the current state.

In all source code and documentation, units of measure are given in the correct SI-compliant capitalization
regardless of any coding style. For example, `target_frequency_MHz` is correct as a lowercase snake_case name
despite having capital letters because conventional unit spelling requires so;
`_mhz` would be incorrect because it reads as millihertz. Same goes for `DELAY_us` instead of `DELAY_US` etc.

In Markdown, it is best to avoid formatting for emphasis; prefer plain text instead.
Prefer prose over lists, and avoid excessive formatting in general.
These are not hard rules but rather soft suggestions.

Don't hesitate to use rich Unicode where appropriate; e.g., in HTML reports, prefer `×` over `*` for multiplication,
`µs` over `us` for microseconds, `🠄` instead of `=`/`<=`/`:=` for assignment, `≤` instead of `<=` for less-or-equal,
and so on. Sensible use of emojis is also encouraged, especially in command-line output.

Use logging extensively. Ensure that every significant action/decision/condition is logged.

No need to add tests nor update the design docs for report-generation-related changes (e.g., HTML backend).

## Timing closure

Timing closure is an iterative process of hunting the next bottleneck and adding registers to break combinational paths:

- Set the desired frequency and synthesize the design.
- If f_max > f_target, exit.
- Locate the critical path and break it with a new register stage: the operator's stage that splits the path, or the
  next step of an operator's staging level, whose order was measured.
- Repeat.

This process works regardless of whether the failure to meet timings is caused by too many logic levels or long routing.
Special things to look out for:

- The specific value of f_max is irrelevant; what matters is whether f_max > f_target, so the feedback is strictly
  binary. It is possible that introduction of some stages may cause f_max to tentatively regress, which is a non-issue.
  Keep chasing the critical path regardless! The numeric details are only for locating the next P&R path in the report,
  not for ranking partial progress.
- DO NOT GUESS WHERE THE CRITICAL PATH IS. The process is 100% FEEDBACK-DRIVEN.
  DO NOT PREDEFINE STAGE CONFIGURATIONS TO ITERATE THROUGH THEM BLINDLY, THIS WON'T WORK.
  The process CANNOT SUCCEED UNLESS you read the critical path report after every iteration.
- DSP tiles should begin and end with a register stage: this is guidance for where to add a stage, enforced by nothing.
  If retiming has moved a register away from a DSP tile, it means that the adjacent hop is starving and needs a new
  register there, even if it's not on the critical path.
- A product is cut into a grid of slices by the multiplier width option (the DSP slice operand width), and its register
  count is bounded only by the registers of that grid.
- Operator variants that trade area for latency, and synthesis attributes, are closure levers beside the stages.
- Retiming is sneaky: a moved stage may cause a different path to become critical, so with retiming enabled one needs
  to evaluate the adjacent stages as well.
- Route-dominated is not automatically unstageable: a register roughly halves routing distributed across a path's logic
  levels (one shared `fadd` normalize stage can lift a cluster of rows), but cannot shorten a single high-fanout net.
- On large kernels it is often useful to enable an operator's input and output stages first, before hunting the critical
  path inside it: they draw a clear register boundary between the ZISC kernel and the operator circuits.
  This usually pays off if the operator modules sit far enough from the kernel in the fabric.

More pipeline stages do not necessarily improve f_max, and can cost both timing and area. Every optional stage spreads
that operator's flip-flops across more slices; on a wide, register-pressure-heavy datapath this adds routing congestion,
so a congestion-bound design gets slower as stages are added even though no logic path got longer. When the critical
path is routing-dominated -- most of the delay is wire across only a few logic levels -- and adding a stage near it
makes things worse, the design is over-pipelined, not under-pipelined: strategically removing stages can raise f_max and
free flip-flops at the same time.

A robust closure procedure that accounts for this starts lean and adds back one stage at a time:

- Disable every optional stage.
- Read the critical path and judge, from the logic and the physics, whether it is the true bottleneck or merely a
  retiming casualty -- a path that only looks critical because a register was retimed away from the real cone. A true
  bottleneck is a recognizable deep operation (a wide barrel shift, a long carry chain, a DSP cascade); a casualty is an
  incidental cone that a stage added elsewhere will relieve.
- Add exactly one stage, at the boundary that splits the true bottleneck, and re-measure. Adding stages one at a time
  this way logic-balances a routing-dominated design without over-populating it with flip-flops.
- Repeat until f_max clears the target.

By default, closure must be achieved at the lowest speed grade.
In wide numeric formats (where the float mantissa is wider than 23 bits, or where integers are wider than 32 bits),
where it is proven to be impossible to close timings by adding stages alone,
it is permitted to switch to a target chip with a higher speed grade.
If a test is switched to a higher speed grade, the user must be explicitly notified.

## Verification

Entirely driven by `nox`; read the `noxfile.py` for details and follow its recommendations.
Tests may take a long time to run; if there is no output, assume they are still running, not stuck,

A pushed commit whose message contains `#yolo` skips CI on every branch but main; reserve it for trivial commits.

Treat all code as suspect and likely defective until proven otherwise through testing. A passing build, a clean type
check, a green-looking review, or code that merely reads as correct is not evidence of correctness -- only a test that
exercises the behavior and could have failed is. When in doubt, assume the path is untested and the behavior is wrong
until a kernel demonstrates otherwise.

Prefer API-level black-box kernel tests over intrusive tests: a specific kernel exercising the target path,
driven through the public API (e.g., `holoso.synthesize(fn, ops).numerical_model.elaborate()` etc),
asserting mostly on publicly observable behavior -- output values against a reference,
persistent state across transactions, typed-port metadata, error diagnostics -- not on internal structures.
Such black-box tests are more likely to survive a deep refactoring.
White-box tests remain valuable only where pure black-box tests are impractical.

Whenever a defect is found (whether by a review agent or reported by a user), you MUST add a regression test that
is verified to crash with the defect in place, and pass once the fix is implemented.
This requirement does not apply whenever it contradicts other rules.

Use your best judgement as to which features do not need test coverage. For example, the following should be avoided:
- parameter validation in developer-only features;
- HTML layout correctness;
- white-box tests of implementation details rather than behaviors;
- rejection of invalid inputs where an exception is raised.

The following tests must not exist, and if one is found it must be removed on the spot:
- tests of development-only features;
- tests of tests;
- tests of refusals;
- feature-removal tests;
- duplicate tests;
- tests that always succeed.

Never write tests for tests or test fixtures.

## Review loop

After every change or milestone, or when explicitly prompted, run the multi-agent review/refine loop:
invoke the `review-loop` skill and follow it. See `.claude/skills/review-loop/SKILL.md`
