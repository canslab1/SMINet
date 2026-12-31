"""三張資料表（.parquet，另可附.csv）與執行設定（run.json）。"""
from __future__ import annotations
import json
from dataclasses import fields
from pathlib import Path
import networkx as nx
import pandas as pd
from .. import __version__
from ..core.params import Params, param_values, validate
from ..core.structure import decode, encode

TABLES = ("persons", "places", "mirrors")


def save_run(folder, world, params, seed, lost, csv=False):
    """寫出一次生成的全部資料；回傳寫出的檔案清單。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, t in encode(world).items():
        t.to_parquet(folder / f"{name}.parquet", index=False)
        out.append(folder / f"{name}.parquet")
        if csv:
            t.to_csv(folder / f"{name}.csv", index=False)
            out.append(folder / f"{name}.csv")
    meta = {"sminet_version": __version__, "population": world.N, "seed": seed, "unrealised": lost,
            "params": param_values(params)}
    (folder / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    return [*out, folder / "run.json"]


def _tuple(x):
    """將JSON讀回的巢狀list還原為Params所用的tuple。"""
    return tuple(_tuple(y) for y in x) if isinstance(x, list) else x


def load_run(folder):
    """讀回save_run的輸出；資料表須通過D-14的值域檢查，參數須通過V-01至V-05。"""
    folder = Path(folder)
    world = decode({n: pd.read_parquet(folder / f"{n}.parquet") for n in TABLES})
    meta = json.loads((folder / "run.json").read_text("utf-8"))
    known = {f.name for f in fields(Params)}
    if set(meta["params"]) != known:
        raise ValueError("run.json的參數名稱與本版程式不符")
    p = Params(**{k: _tuple(v) for k, v in meta["params"].items()})
    validate(p)
    return world, p, meta["seed"], meta["unrealised"]


def export_graphml(path, graph):
    """將NetworkX二分圖寫為GraphML；節點改以P0、E0等字串命名。"""
    nx.write_graphml(nx.relabel_nodes(graph, {v: f"{v[0]}{v[1]}" for v in graph}), path)
