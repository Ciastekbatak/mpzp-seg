#!/usr/bin/env python3
"""Wave 1 live prober for Polish municipal MPZP WMS/WFS and ArcGIS REST endpoints."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

CANDIDATES = [
    {
        "city": "Warszawa",
        "teryt": "146501_1",
        "wms": ["https://wms.um.warszawa.pl/serwis"],
        "wfs": [
            "https://wfs.um.warszawa.pl/serwis",
            "https://wms2.um.warszawa.pl/geoserver/wfs/wfs",
        ],
        "arcgis_rest": [
            "https://mapa.um.warszawa.pl/arcgis/rest/services",
        ],
    },
    {
        "city": "Krakow",
        "teryt": "126101_1",
        "wms": [
            "https://msip.um.krakow.pl/arcgis/services/Obserwatorium/BP_MPZP/MapServer/WMSServer",
            "https://msip.um.krakow.pl/image/services/BP/BP_MPZP_Rastry_przyciete_2023/MapServer/WMSServer",
            "https://msip3.um.krakow.pl/server/services/Pobieranie/BP_MPZP_POBIERANIE/MapServer/WMSServer",
        ],
        "wfs": [
            "https://msip3.um.krakow.pl/server/services/Pobieranie/BP_MPZP_POBIERANIE/MapServer/WFSServer",
        ],
        "arcgis_rest": [
            "https://msip.um.krakow.pl/arcgis/rest/services/Obserwatorium/BP_MPZP/MapServer",
            "https://msip3.um.krakow.pl/server/rest/services/Pobieranie/BP_MPZP_POBIERANIE/MapServer",
            "https://msip.um.krakow.pl/image/rest/services/BP",
        ],
    },
    {
        "city": "Wroclaw",
        "teryt": "026401_1",
        "wms": [
            "https://gis1.um.wroc.pl/arcgis/services/ogc/OGC_mpzp/MapServer/WMSServer",
            "http://gis1.um.wroc.pl/arcgis/services/ogc/OGC_mpzp/MapServer/WMSServer",
        ],
        "wfs": [
            "https://gis1.um.wroc.pl/arcgis/services/ogc/OGC_mpzp/MapServer/WFSServer",
            "http://gis1.um.wroc.pl/arcgis/services/ogc/OGC_mpzp/MapServer/WFSServer",
        ],
        "arcgis_rest": [
            "https://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer",
            "http://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer",
            "https://gis1.um.wroc.pl/arcgis/rest/services",
        ],
    },
    {
        "city": "Gdansk",
        "teryt": "226101_1",
        "wms": [
            "https://geogdansk.pl/server/services/WUiA/MPZP_APP_GML/MapServer/WMSServer",
        ],
        "wfs": [
            "https://geogdansk.pl/server/services/WUiA/MPZP_APP_GML/MapServer/WFSServer",
        ],
        "arcgis_rest": [
            "https://geogdansk.pl/server/rest/services",
            "https://geogdansk.pl/server/rest/services/WUiA",
        ],
    },
    {
        "city": "Poznan",
        "teryt": "306401_1",
        "wms": [
            "https://gis.mpu.pl/server/services/ZbiorDanychPrzestrzennychMPZP/MapServer/WMSServer",
        ],
        "wfs": [
            "https://gis.mpu.pl/server/services/Hosted/ZbiorDanychPrzestrzennychMPZP/MapServer/WFSServer",
        ],
        "arcgis_rest": [
            "https://gis.mpu.pl/server/rest/services",
            "https://gis.mpu.pl/server/rest/services/Hosted",
        ],
    },
    {
        "city": "Katowice",
        "teryt": "246901_1",
        "wms": [
            "https://emapa.katowice.eu/arcgis/services/MPZP/MapServer/WMSServer",
        ],
        "wfs": [
            "https://emapa.katowice.eu/arcgis/services/MPZP/MapServer/WFSServer",
        ],
        "arcgis_rest": [
            "https://emapa.katowice.eu/arcgis/rest/services",
            "https://emapa.katowice.eu/arcgis/rest/services/MPZP/MapServer",
        ],
    },
    {
        "city": "Gdynia",
        "teryt": "226201_1",
        "wms": [
            "https://geo.bppmg.pl/server/services/MPZP/ZbiorDanychPrzestrzennychMPZP/MapServer/WMSServer",
        ],
        "wfs": [
            "https://geo.bppmg.pl/server/services/MPZP/ZbiorDanychPrzestrzennychMPZP/MapServer/WFSServer",
        ],
        "arcgis_rest": [
            "https://geo.bppmg.pl/server/rest/services",
            "https://geo.bppmg.pl/server/rest/services/MPZP",
        ],
    },
    {
        "city": "Bialystok",
        "teryt": "206101_1",
        "wms": [
            "https://wms.gisbialystok.pl/arcgis/services/MPZP_WMS/MapServer/WMSServer",
        ],
        "wfs": [],
        "arcgis_rest": [
            "https://wms.gisbialystok.pl/arcgis/rest/services",
            "https://wms.gisbialystok.pl/arcgis/rest/services/MPZP_WMS/MapServer",
        ],
    },
    {
        "city": "NATIONAL_KIMPZP_AND_RU",
        "teryt": "000000_0",
        "wms": [
            "https://mapy.geoportal.gov.pl/wss/ext/KrajowaIntegracjaMiejscowychPlanowZagospodarowaniaPrzestrzennego",
            "https://rejestr-urbanistyczny.gov.pl/uslugi-sieciowe/wms-mpzp/wms",
        ],
        "wfs": [
            "https://rejestr-urbanistyczny.gov.pl/uslugi-sieciowe/wfs-mpzp/wfs",
        ],
        "arcgis_rest": [],
    },
]


def strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def probe_wms(client: httpx.Client, url: str) -> dict[str, Any]:
    out: dict[str, Any] = {"url": url, "ok": False}
    try:
        r = client.get(url, params={"SERVICE": "WMS", "REQUEST": "GetCapabilities"}, follow_redirects=True)
        out["status"] = r.status_code
        if r.status_code == 200 and "<" in r.text[:200]:
            root = ET.fromstring(r.content)
            out["version"] = root.attrib.get("version", "")
            layers = []
            for elem in root.iter():
                if strip_ns(elem.tag) == "Layer":
                    name = None
                    title = None
                    for child in elem:
                        ct = strip_ns(child.tag)
                        if ct == "Name" and child.text:
                            name = child.text.strip()
                        elif ct == "Title" and child.text:
                            title = child.text.strip()
                    if name:
                        layers.append({"name": name, "title": title or ""})
            out["layer_count"] = len(layers)
            mpzp_layers = [
                l for l in layers
                if any(k in (l["name"] + " " + l["title"]).lower() for k in ["mpzp", "plan", "przeznac", "teren", "stref", "rastr", "rysun"])
            ]
            out["sample_layers"] = (mpzp_layers or layers)[:15]
            out["ok"] = len(layers) > 0
        else:
            out["error"] = f"HTTP {r.status_code}, len={len(r.content)}"
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def probe_wfs(client: httpx.Client, url: str) -> dict[str, Any]:
    out: dict[str, Any] = {"url": url, "ok": False}
    try:
        r = client.get(url, params={"SERVICE": "WFS", "REQUEST": "GetCapabilities"}, follow_redirects=True)
        out["status"] = r.status_code
        if r.status_code == 200 and "<" in r.text[:200]:
            root = ET.fromstring(r.content)
            out["version"] = root.attrib.get("version", "")
            fts = []
            for elem in root.iter():
                if strip_ns(elem.tag) == "FeatureType":
                    name = None
                    title = None
                    for child in elem:
                        ct = strip_ns(child.tag)
                        if ct == "Name" and child.text:
                            name = child.text.strip()
                        elif ct == "Title" and child.text:
                            title = child.text.strip()
                    if name:
                        fts.append({"name": name, "title": title or ""})
            out["feature_type_count"] = len(fts)
            mpzp_fts = [
                f for f in fts
                if any(k in (f["name"] + " " + f["title"]).lower() for k in ["mpzp", "plan", "przeznac", "teren", "stref", "wydziel", "funkcj", "app"])
            ]
            out["sample_feature_types"] = (mpzp_fts or fts)[:15]
            out["ok"] = len(fts) > 0
        else:
            out["error"] = f"HTTP {r.status_code}, len={len(r.content)}"
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def probe_arcgis_rest(client: httpx.Client, url: str) -> dict[str, Any]:
    out: dict[str, Any] = {"url": url, "ok": False}
    try:
        r = client.get(url, params={"f": "pjson"}, follow_redirects=True)
        out["status"] = r.status_code
        if r.status_code == 200:
            data = r.json()
            if "error" in data:
                out["error"] = str(data["error"])[:200]
            else:
                out["ok"] = True
                if "folders" in data:
                    out["folders"] = data["folders"][:20]
                if "services" in data:
                    out["services"] = data["services"][:30]
                if "layers" in data:
                    out["layers"] = [
                        {"id": l.get("id"), "name": l.get("name")}
                        for l in data["layers"][:25]
                    ]
        else:
            out["error"] = f"HTTP {r.status_code}"
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def main() -> int:
    results = []
    with httpx.Client(timeout=httpx.Timeout(12.0, connect=6.0), verify=False) as client:
        for cand in CANDIDATES:
            city_res: dict[str, Any] = {
                "city": cand["city"],
                "teryt": cand["teryt"],
                "probed_at_utc": datetime.now(timezone.utc).isoformat(),
                "wms": [probe_wms(client, u) for u in cand["wms"]],
                "wfs": [probe_wfs(client, u) for u in cand["wfs"]],
                "arcgis_rest": [probe_arcgis_rest(client, u) for u in cand["arcgis_rest"]],
            }
            results.append(city_res)
            w_ok = sum(1 for x in city_res["wms"] if x["ok"])
            f_ok = sum(1 for x in city_res["wfs"] if x["ok"])
            r_ok = sum(1 for x in city_res["arcgis_rest"] if x["ok"])
            print(f"[{cand['city']}] WMS ok={w_ok}/{len(cand['wms'])} | WFS ok={f_ok}/{len(cand['wfs'])} | REST ok={r_ok}/{len(cand['arcgis_rest'])}", flush=True)

    out_path = Path("out/probes/wave1_raw_probes.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved detailed probe results to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
