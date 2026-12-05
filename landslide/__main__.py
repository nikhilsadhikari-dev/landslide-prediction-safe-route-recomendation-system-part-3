"""Command line interface.

  python -m landslide predict  --lat -22.28 --lon -42.53 [--rain 80,60,30,10,0,0,0] [--online]
  python -m landslide batch    input.csv output.csv
  python -m landslide route    --start=-22.28,-42.53 --end=-22.15,-42.60 [--block 0.75] [--geojson out.geojson]
  python -m landslide serve    [--port 8000]
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import pandas as pd


def _pair(s):
    a, b = (float(x) for x in s.split(","))
    return a, b


def _rain(s):
    return None if not s else [float(x) for x in s.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="landslide")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True); p.add_argument("--rain"); p.add_argument("--date")
    p.add_argument("--online", action="store_true")
    b = sub.add_parser("batch"); b.add_argument("input"); b.add_argument("output")
    r = sub.add_parser("route"); r.add_argument("--start", type=_pair, required=True)
    r.add_argument("--end", type=_pair, required=True); r.add_argument("--rain"); r.add_argument("--block", type=float)
    r.add_argument("--resolution", type=float, default=1.0); r.add_argument("--roads")
    r.add_argument("--geojson"); r.add_argument("--online", action="store_true")
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("landslide.api:app", host=a.host, port=a.port)
        return

    from .predictor import get_predictor
    from .providers import OnlineProvider, ReferenceProvider
    pred = get_predictor()

    if a.cmd == "batch":
        df = pd.read_csv(a.input)
        out = pd.concat([df.reset_index(drop=True), pred.predict_frame(df)], axis=1)
        out.to_csv(a.output, index=False)
        print(f"wrote {len(out)} predictions -> {a.output}")
        return

    prov = OnlineProvider() if a.online else ReferenceProvider()
    when = date.fromisoformat(a.date) if getattr(a, "date", None) else None
    if a.cmd == "predict":
        feats = prov.get_features(pd.DataFrame([{"latitude": a.lat, "longitude": a.lon}]), when, _rain(a.rain))
        print(json.dumps(pred.predict_one(feats.iloc[0].to_dict()), indent=2, default=str))
    elif a.cmd == "route":
        from .routing import SafeRouter, to_geojson
        roads = json.load(open(a.roads)) if a.roads else None
        res = SafeRouter(pred, prov).route(a.start, a.end, mode="roads" if roads else "grid", roads_geojson=roads,
                                           rain_mm=_rain(a.rain), block_threshold=a.block, resolution_km=a.resolution)
        if a.geojson:
            json.dump(to_geojson(res), open(a.geojson, "w"))
        summary = {k: {kk: vv for kk, vv in res[k].items() if kk != "coordinates"} for k in ("recommended", "shortest")}
        summary["risk_reduction_vs_shortest"] = res["risk_reduction_vs_shortest"]
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
