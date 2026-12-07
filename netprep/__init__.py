"""Network preparation: bare WDSRD models -> cleaned nets with synthetic demand.

This package holds the two things this repo needs from the sibling research
repo ``../salhab_tunable``, ported verbatim so the demand realizations reproduce
that corpus bit-for-bit:

``network.py``  EPANET ``.inp`` -> flat array :class:`Network` (incidence,
                Hazen-Williams resistances, elevations, base demands, source
                mask), plus :func:`passive_model` -- the "CLEANING": the
                actuator-free initial state (controls stripped, tanks frozen to
                fixed-head boundary nodes at their initial water surface,
                pre-existing pumps/valves contracted when their flanges are
                collocated or bridged as an open pipe when genuinely apart, so
                stripping an actuator never deletes a demand node). Port of
                ``salhab_tunable/src/cl_wdn/network.py``, plus
                :func:`reallocate_demand_by_length` (ported from that repo's
                ``src/local_rule/data.py``) and the local network registry.

``demand.py``   Synthetic per-node 5-min diurnal demand: a top-down
                cyclostationary NORTA generator (Kossieris et al. 2019) with
                skewed-Gaussian category shapes (SIMDEUM lineage), per-node
                phase jitter, log-normal AR(1) noise and the CV aggregation
                scaling law. Port of ``salhab_tunable/src/cl_wdn/demand.py``
                with RNG streams byte-preserved; :func:`write_epanet` is
                extended with ``write_base`` / ``drop_unused_patterns`` (see
                its docstring -- the upstream version writes patterns only,
                which is wrong once the demand has been reallocated).

Demand keying
-------------
The realization is keyed to the network NAME via ``zlib.crc32``, and the name
that reproduces the salhab_tunable corpus is its id (``Network-KY3``), NOT the
local name (``morganfield``). Always resolve through
:func:`network.tunable_id`; :func:`network.load` does this for you.

Scope
-----
Preparation only: bare models in, cleaned models with demand out. No actuator
placement lives here -- that is a separate, later decision.
"""

from netprep.network import (
    NETWORKS,
    Network,
    from_inp,
    from_wn,
    inp_path,
    load,
    passive_model,
    reallocate_demand_by_length,
    tunable_id,
)
from netprep.demand import (
    DemandSeries,
    assign_categories,
    diurnal_shape,
    generate_demand,
    network_fractions,
    write_epanet,
)

__all__ = [
    "NETWORKS",
    "Network",
    "from_inp",
    "from_wn",
    "inp_path",
    "load",
    "passive_model",
    "reallocate_demand_by_length",
    "tunable_id",
    "DemandSeries",
    "assign_categories",
    "diurnal_shape",
    "generate_demand",
    "network_fractions",
    "write_epanet",
]
