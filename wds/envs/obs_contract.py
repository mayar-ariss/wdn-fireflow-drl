from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence
import hashlib
import json


@dataclass(frozen=True)
class ObsFeature:
    name: str
    asset_type: str
    asset_id: Optional[str]
    units: str
    scale: str
    meta: Dict[str, Any]


@dataclass(frozen=True)
class ObsSegment:
    name: str
    start: int
    length: int
    meta: Dict[str, Any]


@dataclass(frozen=True)
class ObsContract:
    features: List[ObsFeature]
    segments: List[ObsSegment]

    @property
    def obs_dim(self) -> int:
        return len(self.features)

    def hash(self) -> str:
        payload = {
            "features": [asdict(f) for f in self.features],
            "segments": [asdict(s) for s in self.segments],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()

    def to_feature_map(self) -> Dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "features": [{**asdict(f), "i": i} for i, f in enumerate(self.features)],
            "segments": [asdict(s) for s in self.segments],
            "contract_hash": self.hash(),
        }


def build_obs_contract(
    *,
    junction_ids: Sequence[str],
    tank_ids: Sequence[str],
    pump_ids: Sequence[str],
    valve_specs: Sequence[Dict[str, str]],
) -> ObsContract:
    features: List[ObsFeature] = []
    segments: List[ObsSegment] = []

    def add_segment(name: str, new_features: List[ObsFeature], meta: Dict[str, Any]) -> None:
        start = len(features)
        features.extend(new_features)
        segments.append(ObsSegment(name=name, start=start, length=len(new_features), meta=meta))

    def per_asset(seg: str, name: str, asset: str, ids: Sequence[str], units: str, scale: str):
        return [ObsFeature(name, asset, aid, units, scale, {"segment": seg}) for aid in ids]

    add_segment(
        "junction_service",
        per_asset("junction_service", "pressure", "junction", junction_ids, "m", "raw"),
        {"ids": list(junction_ids), "service_type": "pressure", "units": "m", "scale": "raw"},
    )

    add_segment(
        "tank_levels",
        per_asset("tank_levels", "tank_level", "tank", tank_ids, "m", "raw"),
        {"ids": list(tank_ids), "units": "m", "scale": "raw"},
    )

    add_segment(
        "tank_level_deltas",
        per_asset("tank_level_deltas", "tank_delta", "tank", tank_ids, "m", "raw"),
        {"ids": list(tank_ids), "units": "m", "scale": "raw"},
    )

    add_segment(
        "time_features",
        [
            ObsFeature("time_sin", "time", None, "", "sin", {"segment": "time_features"}),
            ObsFeature("time_cos", "time", None, "", "cos", {"segment": "time_features"}),
        ],
        {"encoding": "sin_cos"},
    )

    add_segment(
        "pump_speeds",
        per_asset("pump_speeds", "pump_speed", "pump", pump_ids, "", "raw"),
        {"ids": list(pump_ids), "scale": "raw"},
    )

    add_segment(
        "pump_status",
        per_asset("pump_status", "pump_status", "pump", pump_ids, "", "0_1"),
        {"ids": list(pump_ids), "encoding": "0_1"},
    )

    valve_ids = [v["id"] for v in valve_specs]
    valve_types = [v.get("type", "").upper() for v in valve_specs]
    add_segment(
        "valve_settings",
        [
            ObsFeature(
                name="valve_setting",
                asset_type="valve",
                asset_id=vid,
                units="",
                scale="raw",
                meta={"segment": "valve_settings", "valve_type": vtype},
            )
            for vid, vtype in zip(valve_ids, valve_types)
        ],
        {"ids": valve_ids, "valve_types": valve_types},
    )

    add_segment(
        "valve_status",
        per_asset("valve_status", "valve_status", "valve", valve_ids, "", "0_1"),
        {"ids": valve_ids, "encoding": "0_1"},
    )

    add_segment(
        "junction_fire_request",
        per_asset("junction_fire_request", "fire_request_lps", "junction", junction_ids, "LPS", "raw"),
        {"ids": list(junction_ids), "units": "LPS", "scale": "raw"},
    )

    return ObsContract(features=features, segments=segments)
