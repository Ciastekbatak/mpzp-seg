#!/usr/bin/env python3
"""Inspect Gdansk, Poznan, Katowice, Gdynia fields + test KIMPZP raster coverage."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx


def main() -> int:
    out: dict[str, Any] = {}
    with httpx.Client(timeout=20.0, verify=False) as c:
        targets = [
            ("Gdansk_L0", "https://geogdansk.pl/server/rest/services/WUiA/MPZP/MapServer/0"),
            ("Poznan_L6", "https://gis.mpu.pl/server/rest/services/ZbiorDanychPrzestrzennychMPZP/MapServer/6"),
            ("Poznan_L7_Rysunki", "https://gis.mpu.pl/server/rest/services/ZbiorDanychPrzestrzennychMPZP/MapServer/7"),
            ("Gdynia_Rysunki", "https://geo.bppmg.pl/server/rest/services/MPZP/Rysunki_plan%C3%B3w/MapServer"),
            ("Gdynia_Granice_L0", "https://geo.bppmg.pl/server/rest/services/MPZP/Granice_plan%C3%B3w/MapServer/0"),
        ]
        for name, url in targets:
            try:
                meta = c.get(url, params={"f": "pjson"}).json()
                info: dict[str, Any] = {
                    "name": meta.get("name"),
                    "fields": [f["name"] for f in meta.get("fields", [])],
                    "extent": meta.get("extent"),
                }
                if "layers" in meta:
                    info["layers"] = [(l["id"], l["name"]) for l in meta["layers"][:10]]
                if url[-1].isdigit():
                    cnt = c.get(url + "/query", params={"where": "1=1", "returnCountOnly": "true", "f": "json"}).json()
                    smp = c.get(
                        url + "/query",
                        params={"where": "1=1", "outFields": "*", "resultRecordCount": 2, "outSR": 2180, "f": "json"},
                    ).json()
                    info["count"] = cnt
                    info["samples"] = [f.get("attributes") for f in smp.get("features", [])[:2]]
                out[name] = info
            except Exception as e:
                out[name] = {"error": repr(e)}

        # Inspect Katowice WFS DescribeFeatureType
        try:
            r = c.get(
                "https://emapa.katowice.eu/arcgis/services/MPZP/MapServer/WFSServer",
                params={"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "DescribeFeatureType", "TYPENAMES": "MPZP:MPZP_Tereny"},
            )
            root = ET.fromstring(r.content)
            fields = [el.attrib.get("name") for el in root.iter() if el.tag.endswith("element") and el.attrib.get("name")]
            out["Katowice_WFS_fields"] = fields[:30]
        except Exception as e:
            out["Katowice_WFS_fields"] = {"error": repr(e)}

        # Inspect Poznan WFS sample attributes
        try:
            r = c.get(
                "https://gis.mpu.pl/server/services/Hosted/ZbiorDanychPrzestrzennychMPZP/MapServer/WFSServer",
                params={
                    "SERVICE": "WFS",
                    "VERSION": "2.0.0",
                    "REQUEST": "GetFeature",
                    "TYPENAMES": "ZbiorDanychPrzestrzennychMPZP:app.WydzieleniePlanistyczne.MPZP",
                    "COUNT": "1",
                },
            )
            root = ET.fromstring(r.content)
            attrs = {}
            for el in root.iter():
                tag = el.tag.split("}", 1)[-1]
                if el.text and el.text.strip() and tag not in {"posList", "pos"}:
                    attrs[tag] = el.text.strip()[:80]
            out["Poznan_WFS_sample_attrs"] = attrs
        except Exception as e:
            out["Poznan_WFS_sample_attrs"] = {"error": repr(e)}

        # Inspect Krakow WMS & Gdansk WMS availability on WUiA/MPZP
        for wname, wurl in [
            ("Gdansk_MPZP_WMS", "https://geogdansk.pl/server/services/WUiA/MPZP/MapServer/WMSServer"),
            ("Gdansk_MPZP_NA_WMS", "https://geogdansk.pl/server/services/WUiA/MPZP_NA_WMS/MapServer/WMSServer"),
        ]:
            try:
                r = c.get(wurl, params={"SERVICE": "WMS", "REQUEST": "GetCapabilities"})
                out[wname] = {"status": r.status_code, "len": len(r.content), "has_wms": "WMS_Capabilities" in r.text or "WMT_MS_Capabilities" in r.text}
            except Exception as e:
                out[wname] = {"error": repr(e)}

    out_path = Path("out/probes/wave1_details.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False)[:4500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
