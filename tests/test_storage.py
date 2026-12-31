"""儲存層：往返不變、拒絕毀損資料。"""
import networkx as nx
import pandas as pd
import pytest
from sminet.storage import export_graphml, load_run, save_run


def test_round_trip(session, tmp_path):
    save_run(tmp_path, session.world, session.params, session.seed, session.lost, csv=True)
    w, p, seed, lost = load_run(tmp_path)
    assert w == session.world and p == session.params and (seed, lost) == (session.seed, session.lost)
    assert (tmp_path / "mirrors.csv").exists()


def test_corrupted_table_is_rejected(session, tmp_path):
    save_run(tmp_path, session.world, session.params, session.seed, session.lost)
    f = tmp_path / "persons.parquet"
    pd.read_parquet(f).assign(role=99).to_parquet(f, index=False)
    with pytest.raises(ValueError):
        load_run(tmp_path)


def test_graphml(session, tmp_path):
    export_graphml(tmp_path / "g.graphml", session.graph)
    G = nx.read_graphml(tmp_path / "g.graphml")
    assert G.number_of_edges() == session.graph.number_of_edges() and G.nodes["P0"]["bipartite"] == 0
