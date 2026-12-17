import json
import threading
import urllib.error
import urllib.request

import pandas as pd
import pytest

from sg_ev_rl.experiments.shadow_replay import check_snapshots
from sg_ev_rl.shadow.server import make_server


@pytest.fixture
def server(tmp_path):
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"summary": {}, "frames": [], "plans": [], "ports": []}))
    srv = make_server(replay, 0)  # port 0: any free port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_page_and_replay_are_served_read_only(server):
    page = urllib.request.urlopen(server + "/").read().decode()
    assert "/api/replay.json" in page and "nothing is sent to chargers" in page
    assert json.load(urllib.request.urlopen(server + "/api/replay.json")) == {
        "summary": {}, "frames": [], "plans": [], "ports": []}
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(server + "/api/control")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:  # no write method exists
        urllib.request.urlopen(urllib.request.Request(server + "/api/replay.json", data=b"{}", method="POST"))
    assert e.value.code == 501


def test_server_binds_to_localhost_only(server, tmp_path):
    assert make_server(tmp_path / "x.json", 0).server_address[0] == "127.0.0.1"


def test_check_snapshots_reports_the_largest_gap():
    ts = pd.date_range("2026-10-05 00:00", periods=12, freq="5min").delete(5)  # one missed poll
    snaps = pd.DataFrame({"ts": ts})
    lo, hi = pd.Timestamp("2026-10-05 00:00"), pd.Timestamp("2026-10-05 01:00")
    assert check_snapshots(snaps, lo, hi) == 10.0
    assert check_snapshots(snaps[snaps["ts"] < "2026-10-05 00:30"], lo, hi) == 40.0  # trailing gap to the window end
    with pytest.raises(ValueError):
        check_snapshots(snaps, pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-02"))
