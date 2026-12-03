import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from holoso import Options

from .._detect import find_tool, require_tool
from .._synth import CommandSpec, OocDesign, ResourceUse, SourceFile, SynthArtifact, SynthReport, run_logged
from .._flow_id import DeviceClass, FlowId, SpeedGrade
from ._flow import Flow

_TCL = "run_vivado.tcl"
_XDC = "ooc.xdc"
_LOG = "vivado_run.log"  # our captured stdout; Vivado writes its own vivado.log in the same dir
_UTIL = "utilization.rpt"
_UTIL_HIERARCHY = "utilization_hierarchy.rpt"
_TIMING = "worst_path.rpt"
_ROUTE = "route_status.rpt"


@dataclass(frozen=True, slots=True)
class XilinxPart:
    name: str = "xc7a35tcsg324-1"

    @classmethod
    def of(cls, device_class: DeviceClass, speed_grade: SpeedGrade) -> Self:
        size = 100 if device_class is DeviceClass.LARGE else 35
        grade = {SpeedGrade.SLOWEST: 1, SpeedGrade.MIDDLE: 2, SpeedGrade.FASTEST: 3}[speed_grade]
        return cls(f"xc7a{size}tcsg324-{grade}")


@dataclass(frozen=True, slots=True)
class VivadoArtix7Flow(Flow):
    part: XilinxPart = field(default_factory=XilinxPart)
    target_frequency_MHz: float = 100.0
    options: dict[str, Any] = field(default_factory=dict)

    def available(self) -> bool:
        return find_tool("vivado") is not None

    def attributed(self, options: Options) -> Options:
        # Vivado keeps a `case` ROM in LUT logic (5-10 percent of a large machine) unless its read register carries the
        # attribute, and so it does the exp2 and log2 tables; every other tool decides by its own cost model.
        rom = {"rom_style": "block"}
        operator = options.operator
        fexp2, flog2 = operator.fexp2, operator.flog2
        return dataclasses.replace(
            options,
            ucode_rom_attrs=options.ucode_rom_attrs or rom,
            operator=dataclasses.replace(
                operator,
                fexp2=fexp2 if fexp2 is None or fexp2.rom_attrs else dataclasses.replace(fexp2, rom_attrs=rom),
                flog2=flog2 if flog2 is None or flog2.rom_attrs else dataclasses.replace(flog2, rom_attrs=rom),
            ),
        )

    def prepare(self, design: OocDesign) -> SynthArtifact:
        top = design.top
        src = design.files
        verilog_paths = [source.path for source in src]

        period_ns = 1000.0 / self.target_frequency_MHz
        xdc = SourceFile(Path(_XDC), f"create_clock -name clk -period {period_ns:.4f} [get_ports clk]\n")
        tcl = SourceFile(Path(_TCL), _tcl(top, self.part.name, verilog_paths))
        commands = [CommandSpec(["vivado", "-mode", "batch", "-source", _TCL, "-nojournal"])]

        def runner(directory: Path) -> SynthReport:
            env = dict(os.environ)
            env["HOME"] = str(directory / ".vivado_home")
            run_logged(
                [require_tool("vivado"), "-mode", "batch", "-source", _TCL, "-nojournal"],
                directory / _LOG,
                cwd=directory,
                env=env,
            )
            return _parse(self, directory)

        return SynthArtifact(
            flow=FlowId.VIVADO_ARTIX7, top=top, files=[*src, xdc, tcl], commands=commands, runner=runner
        )


def _tcl(top: str, part: str, verilog_paths: list[Path]) -> str:
    read_list = " ".join(_tcl_quote(path.as_posix()) for path in verilog_paths)
    return "\n".join(
        [
            f"read_verilog [list {read_list}]",
            f"read_xdc {_XDC}",
            f"synth_design -top {top} -part {part} -mode out_of_context "
            "-directive PerformanceOptimized -global_retiming on -resource_sharing off",
            "opt_design -directive Default",
            "place_design -directive Default",
            "route_design -directive Default -tns_cleanup",
            f"report_route_status -file {_ROUTE}",
            f"report_utilization -file {_UTIL}",
            # By default the hierarchy omits cells under a primitive-count threshold, a small block RAM owner included.
            f"report_utilization -hierarchical -hierarchical_min_primitive_count 0 -file {_UTIL_HIERARCHY}",
            f"report_timing -delay_type max -max_paths 1 -nworst 1 -file {_TIMING}",
            "",
        ]
    )


def _tcl_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("[", "\\[").replace("]", "\\]")
    )
    return f'"{escaped}"'


def _parse_utilization(text: str) -> dict[str, ResourceUse]:
    # Each resource row is "| <Site Type> | <Used> | <Fixed> | [<Prohibited> |] <Available> | <Util%> |".
    # Available is the cell just before the trailing Util% column, which is robust to the optional Prohibited column.
    resources: dict[str, ResourceUse] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.split("|")]
        if len(cells) >= 6 and cells[1] and cells[2].isdigit() and cells[-3].isdigit():
            resources[cells[1]] = ResourceUse(cells[1], int(cells[2]), int(cells[-3]))
    return resources


def _block_ram_owners(text: str) -> dict[str, int]:
    """
    The hierarchical report's instance rows, indented two spaces a level, as `/`-joined paths with their RAMB36 and
    RAMB18 counts, descendants included; a parenthesized row is its parent's own share and is left out.
    """
    lines = [line for line in text.splitlines() if line.startswith("|")]
    # The header row comes first; a top module named `Instance` repeats the word in its own row.
    start = next(index for index, line in enumerate(lines) if line.split("|")[1].strip() == "Instance")
    header = [cell.strip() for cell in lines[start].split("|")]
    ramb36, ramb18 = header.index("RAMB36"), header.index("RAMB18")
    owners: dict[str, int] = {}
    path: list[str] = []
    for line in lines[start + 1 :]:
        cells = line.split("|")
        name = cells[1].rstrip()
        stripped = name.lstrip()
        if stripped.startswith("("):
            continue
        depth = (len(name) - len(stripped) - 1) // 2
        path[depth:] = [stripped]
        owners["/".join(path)] = int(cells[ramb36]) + int(cells[ramb18])
    return owners


def _parse(flow: VivadoArtix7Flow, directory: Path) -> SynthReport:
    # The timing report covers a partly routed design too, so a route the router gave up on is checked for itself.
    route = (directory / _ROUTE).read_text(errors="replace")
    unrouted = [int(n) for n in re.findall(r"# of (?:unrouted|nets with routing errors)[^:]*:\s*(\d+)", route)]
    if not unrouted:
        raise RuntimeError(f"Vivado route status report had no net counts; see {directory / _ROUTE}")
    if any(unrouted):
        raise RuntimeError(f"Vivado did not route the design completely; see {directory / _ROUTE}")
    timing = (directory / _TIMING).read_text(errors="replace")
    slack_match = re.search(r"Slack\s*\((?:MET|VIOLATED)\)\s*:\s*(-?[0-9.]+)\s*ns", timing)
    if not slack_match:
        raise RuntimeError(f"Vivado timing report had no slack value; see {directory / _TIMING}")
    slack_ns = float(slack_match.group(1))
    target = flow.target_frequency_MHz
    achieved_period_ns = 1000.0 / target - slack_ns
    fmax_MHz = 1000.0 / achieved_period_ns if achieved_period_ns > 0 else float("inf")

    resources = _parse_utilization((directory / _UTIL).read_text(errors="replace"))

    return SynthReport(
        flow=FlowId.VIVADO_ARTIX7,
        target_frequency_MHz=target,
        fmax_MHz=fmax_MHz,
        slack_ns=slack_ns,
        resources=resources,
        artifact_dir=directory,
        logs=[
            directory / _LOG,
            directory / _TIMING,
            directory / _UTIL,
            directory / _UTIL_HIERARCHY,
            directory / _ROUTE,
        ],
        block_ram_owners=_block_ram_owners((directory / _UTIL_HIERARCHY).read_text(errors="replace")),
    )
