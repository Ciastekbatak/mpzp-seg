#!/usr/bin/env python3
"""Deep schema & sample feature probe for verified Polish open-vector MPZP cities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx


def get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> Any:
    try:
        r = client.get(url, params=params, follow_redirects=True)
        if r.status_code != 200:
            return {"_http": r.status_code, "_text": r.text[:250]}
        return r.json()
    except Exception as e:
        return {"_err": repr(e)}


def main() -> int:
    report: dict[str, Any] = {}
    with httpx.Client(timeout=httpx.Timeout(18.0, connect=8.0), verify=False) as client:
        # 1. Krakow
        kr_meta = get_json(client, "https://msip3.um.krakow.pl/server/rest/services/Pobieranie/BP_MPZP_POBIERANIE/MapServer/0", {"f": "pjson"})
        kr_sample = get_json(
            client,
            "https://msip3.um.krakow.pl/server/rest/services/Pobieranie/BP_MPZP_POBIERANIE/MapServer/0/query",
            {"where": "1=1", "outFields": "*", "resultRecordCount": 5, "outSR": 2180, "f": "geojson"},
        )
        kr_count = get_json(
            client,
            "https://msip3.um.krakow.pl/server/rest/services/Pobieranie/BP_MPZP_POBIERANIE/MapServer/0/query",
            {"where": "1=1", "returnCountOnly": "true", "f": "json"},
        )
        report["Krakow"] = {
            "layer_name": kr_meta.get("name"),
            "extent": kr_meta.get("extent"),
            "fields": [f["name"] for f in kr_meta.get("fields", [])],
            "count": kr_count,
            "sample_props": [f.get("properties") for f in kr_sample.get("features", [])[:3]] if isinstance(kr_sample, dict) else kr_sample,
        }

        # 2. Wroclaw
        wr_all = get_json(client, "https://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer", {"f": "pjson"})
        wr_meta = get_json(client, "https://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer/3", {"f": "pjson"})
        wr_sample = get_json(
            client,
            "https://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer/3/query",
            {"where": "1=1", "outFields": "*", "resultRecordCount": 5, "outSR": 2180, "f": "json"},
        )
        wr_count = get_json(
            client,
            "https://gis1.um.wroc.pl/arcgis/rest/services/ogc/OGC_mpzp/MapServer/3/query",
            {"where": "1=1", "returnCountOnly": "true", "f": "json"},
        )
        report["Wroclaw"] = {
            "all_layers": [(l["id"], l["name"]) for l in wr_all.get("layers", [])],
            "layer3_fields": [f["name"] for f in wr_meta.get("fields", [])],
            "layer3_extent": wr_meta.get("extent"),
            "count": wr_count,
            "sample_props": [f.get("attributes") for f in wr_sample.get("features", [])[:3]] if isinstance(wr_sample, dict) else wr_sample,
        }

        # 3. Poznan
        pz_rej = get_json(client, "https://gis.mpu.pl/server/rest/services/REJESTR_MPZP", {"f": "pjson"})
        pz_zb = get_json(client, "https://gis.mpu.pl/server/rest/services/ZbiorDanychPrzestrzennychMPZP/MapServer", {"f": "pjson"})
        pz_hosted = get_json(client, "https://gis.mpu.pl/server/rest/services/Hosted/ZbiorDanychPrzestrzennychMPZP/MapServer", {"f": "pjson"})
        pz_wfs_sample = None
        try:
            r = client.get(
                "https://gis.mpu.pl/server/services/Hosted/ZbiorDanychPrzestrzennychMPZP/MapServer/WFSServer",
                params={
                    "SERVICE": "WFS",
                    "VERSION": "2.0.0",
                    "REQUEST": "GetFeature",
                    "TYPENAMES": "ZbiorDanychPrzestrzennychMPZP:app.WydzieleniePlanistyczne.MPZP",
                    "COUNT": "3",
                },
            )
            pz_wfs_sample = {"status": r.status_code, "preview": r.text[:1200]}
        except Exception as e:
            pz_wfs_sample = {"_err": repr(e)}
        report["Poznan"] = {
            "REJESTR_MPZP": pz_rej,
            "Zbior_layers": [(l["id"], l["name"]) for l in pz_zb.get("layers", [])] if isinstance(pz_zb, dict) else pz_zb,
            "Hosted_layers": [(l["id"], l["name"]) for l in pz_hosted.get("layers", [])] if isinstance(pz_hosted, dict) else pz_hosted,
            "wfs_sample": pz_wfs_sample,
        }

        # 4. Gdansk
        gd_mpzp = get_json(client, "https://geogdansk.pl/server/rest/services/WUiA/MPZP/MapServer", {"f": "pjson"})
        gd_wms = get_json(client, "https://geogdansk.pl/server/rest/services/WUiA/MPZP_NA_WMS/MapServer", {"f": "pjson"})
        gd_brg = get_json(client, "https://geogdansk.pl/server/rest/services/BRG", {"f": "pjson"})
        report["Gdansk"] = {
            "WUiA_MPZP_layers": [(l["id"], l["name"]) for l in gd_mpzp.get("layers", [])] if isinstance(gd_mpzp, dict) else gd_mpzp,
            "WUiA_MPZP_NA_WMS_layers": [(l["id"], l["name"]) for l in gd_wms.get("layers", [])] if isinstance(gd_wms, dict) else gd_wms,
            "BRG_services": gd_brg.get("services") if isinstance(gd_brg, dict) else gd_brg,
        }

        # 5. Bialystok
        bi_meta = get_json(client, "https://wms.gisbialystok.pl/arcgis/rest/services/MPZP_WMS/MapServer/1", {"f": "pjson"})
        bi_sample = get_json(
            client,
            "https://wms.gisbialystok.pl/arcgis/rest/services/MPZP_WMS/MapServer/1/query",
            {"where": "1=1", "outFields": "*", "resultRecordCount": 5, "outSR": 2180, "f": "json"},
        )
        bi_count = get_json(
            client,
            "https://wms.gisbialystok.pl/arcgis/rest/services/MPZP_WMS/MapServer/1/query",
            {"where": "1=1", "returnCountOnly": "true", "f": "json"},
        )
        bi_wfs_dir = get_json(client, "https://wms.gisbialystok.pl/arcgis/rest/services/Uslugi_WFS", {"f": "pjson"})
        report["Bialystok"] = {
            "layer1_name": bi_meta.get("name"),
            "fields": [f["name"] for f in bi_meta.get("fields", [])],
            "extent": bi_meta.get("extent"),
            "count": bi_count,
            "sample_props": [f.get("attributes") for f in bi_sample.get("features", [])[:3]] if isinstance(bi_sample, dict) else bi_sample,
            "Uslugi_WFS": bi_wfs_dir.get("services") if isinstance(bi_wfs_dir, dict) else bi_wfs_dir,
        }

        # 6. Katowice WFS sample
        kat_sample = None
        try:
            r = client.get(
                "https://emapa.katowice.eu/arcgis/services/MPZP/MapServer/WFSServer",
                params={
                    "SERVICE": "WFS",
                    "VERSION": "2.0.0",
                    "REQUEST": "GetFeature",
                    "TYPENAMES": "MPZP:MPZP_Tereny",
                    "COUNT": "3",
                },
            )
            kat_sample = {"status": r.status_code, "preview": r.text[:1400]}
        except Exception as e:
            kat_sample = {"_err": repr(e)}
        report["Katowice"] = {"wfs_sample": kat_sample}

    out = Path("out/probes/wave1_schemas.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}")
    for k, v in report.items():
        print(f"=== {k} ===")
        print(json.dumps(v, ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
