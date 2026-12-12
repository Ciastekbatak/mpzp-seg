#!/usr/bin/env python3
"""Probe setback-line vector layers (Poznan, Wroclaw, Gdansk) + new candidate Polish MPZP cities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx


def main() -> int:
    out: dict[str, Any] = {"setback_layers": {}, "new_cities": {}}
    with httpx.Client(timeout=httpx.Timeout(18.0, connect=7.0), verify=False) as c:
        # 1. Probe setback-line layers
        for name, url in [
            ("Poznan_Setback_L5", "https://gis.mpu.pl/server/rest/services/ZbiorDanychPrzestrzennychMPZP/MapServer/5"),
            ("Wroclaw_Setback_L7", "https://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer/7"),
            ("Gdansk_Lines_L5", "https://geogdansk.pl/server/rest/services/WUiA/MPZP_NA_WMS/MapServer/5"),
        ]:
            try:
                meta = c.get(url, params={"f": "pjson"}).json()
                cnt = c.get(url + "/query", params={"where": "1=1", "returnCountOnly": "true", "f": "json"}).json()
                smp = c.get(
                    url + "/query",
                    params={"where": "1=1", "outFields": "*", "returnGeometry": "true", "resultRecordCount": 5, "outSR": 2180, "f": "json"},
                ).json()
                feats = smp.get("features", [])
                out["setback_layers"][name] = {
                    "name": meta.get("name"),
                    "geometryType": meta.get("geometryType"),
                    "count": cnt,
                    "fields": [f["name"] for f in meta.get("fields", [])],
                    "has_paths": [bool((f.get("geometry") or {}).get("paths")) for f in feats[:3]],
                    "samples": [f.get("attributes") for f in feats[:3]],
                }
            except Exception as e:
                out["setback_layers"][name] = {"error": repr(e)}

        # 2. Probe new candidate Polish cities
        city_probes = [
            ("Gliwice_OWS", "https://geoportal.gliwice.eu/isdp/gs/ows/wms3", {"SERVICE": "WFS", "REQUEST": "GetCapabilities"}),
            ("Gliwice_WMS", "https://geoportal.gliwice.eu/isdp/gs/ows/wms3", {"SERVICE": "WMS", "REQUEST": "GetCapabilities"}),
            ("Olsztyn_REST", "https://msipmo.olsztyn.eu/arcgis/rest/services", {"f": "pjson"}),
            ("Olsztyn_Server", "https://gis.olsztyn.eu/server/rest/services", {"f": "pjson"}),
            ("Lodz_REST", "https://mapa.lodz.pl/arcgis/rest/services", {"f": "pjson"}),
            ("Lodz_InterSIT", "https://gis2.mapa.lodz.pl/arcgis/rest/services", {"f": "pjson"}),
            ("Lublin_REST", "https://geoportal.lublin.eu/arcgis/rest/services", {"f": "pjson"}),
            ("Rzeszow_WFS", "https://gis.erzeszow.pl/wfs/mpzp", {"SERVICE": "WFS", "REQUEST": "GetCapabilities"}),
            ("Rzeszow_REST", "https://gis.erzeszow.pl/arcgis/rest/services", {"f": "pjson"}),
            ("Torun_REST", "https://mapa.um.torun.pl/arcgis/rest/services", {"f": "pjson"}),
            ("Szczecin_REST", "https://geoportal.szczecin.eu/arcgis/rest/services", {"f": "pjson"}),
        ]
        for label, url, params in city_probes:
            try:
                r = c.get(url, params=params, follow_redirects=True)
                out["new_cities"][label] = {
                    "status": r.status_code,
                    "len": len(r.content),
                    "preview": r.text[:400],
                }
            except Exception as e:
                out["new_cities"][label] = {"error": repr(e)}

    p = Path("out/probes/wave_v2_probes.json")
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== SETBACK LAYERS ===")
    print(json.dumps(out["setback_layers"], indent=2, ensure_ascii=False))
    print("=== NEW CITIES SUMMARY ===")
    for k, v in out["new_cities"].items():
        print(f"  {k}: status={v.get('status')} len={v.get('len')} err={v.get('error','')[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
