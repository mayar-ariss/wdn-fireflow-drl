# Actuator glyphs

`pump.svg` and `TCV.svg` are byte-identical copies of `../salhab_tunable/assets/`,
where `src/cl_wdn/plotting.py` draws them as the device symbols of that repo's
network maps. They are the standard P&ID shapes: a centrifugal pump body with a
discharge stub, and a bowtie throttling valve.

They are COPIED rather than referenced because this package must build with the
sibling repo absent — the same rule `tests/test_netprep.py` follows when it skips
its cross-repo parity checks. `figures/common.py` parses them into matplotlib Paths
(`icon_marker`); the shape carries the device class, and colour intensity carries
what the device is doing.

The bowtie file keeps its source name, `TCV.svg` (EPANET's throttle control valve).
The figures use it for every valve, and the shipped model's valves are PRVs.
