"""
Out-of-context (OOC) synthesis-evaluation harness for Holoso-generated modules.

Concrete flows are imported per tool so pulling in one does not require the others. A generated design is one
self-contained Verilog file, so the flow needs nothing beyond the synthesis result:

    import holoso
    from synth import build_compiler_ooc_design
    from synth.flows.yosys import YosysEcp5Flow, Ecp5Device
    flow = YosysEcp5Flow(device=Ecp5Device(), target_frequency_MHz=100.0)
    result = holoso.synthesize(kernel, flow.attributed(options))  # See holoso API
    report = flow.prepare(build_compiler_ooc_design(result)).synthesize()
    print(report.fmax_MHz, report.slack_ns, report.resources["MULT18X18D"].used)

Tool availability is discovered at runtime by checking the `$PATH` and searching a few predefined locations such as
`/usr` and `/opt`. To ensure predictable results it is recommended to ensure the tool of interest is on `$PATH`.
"""

from ._ooc import build_ooc_wrapper as build_ooc_wrapper
from ._synth import OocDesign as OocDesign
from ._synth import SourceFile as SourceFile
from ._synth import build_compiler_ooc_design as build_compiler_ooc_design
from ._synth import SynthReport as SynthReport
