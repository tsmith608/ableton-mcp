import time
import pytest
from MCP_Server import library

TREE = {
    "instruments": [("Drift", True, True, True), ("Broken/Name", True, False, False)],
    "instruments/Drift": [("Warm Pad.adv", False, True, False)],
    "user_library": [("Presets", True, False, False)],
    "user_library/Presets": [("My Bass Rack.adg", False, True, False), ("notes.txt", False, False, False), ("lofi.als", False, True, False)],
    "plugins": [("Vital", False, True, False)],
}


class Connection:
    closed = False

    def send_command(self, command, params):
        assert command == "get_browser_items_at_path"
        if params["path"] not in TREE:
            return {"error": "Unknown or unavailable category", "items": []}
        return {"items": [dict(name=n, is_folder=f, is_loadable=l, is_device=d, uri="uri:" + n)
                          for n, f, l, d in TREE[params["path"]]]}

    def disconnect(self):
        self.closed = True


@pytest.fixture(autouse=True)
def saved(tmp_path, monkeypatch):
    monkeypatch.setenv("ABLETON_MCP_LIBRARY_FILE", str(tmp_path / "deep" / "library.json"))


def run(categories=None):
    connection = Connection()
    library.start_scan(lambda: connection, categories)
    deadline = time.time() + 5
    while library._status["running"] and time.time() < deadline:
        time.sleep(.01)
    assert connection.closed
    return library.status()


def test_scan_then_search():
    with pytest.raises(ValueError, match="scan_library"): library.search("bass")
    result = run(["instruments", "user_library"])
    assert result["scan"]["error"] is None
    assert result["saved"]["instruments"]["items"] == 2
    assert "Broken/Name" in result["saved"]["instruments"]["problems"][0]
    assert library.search("presets bass")["items"][0]["uri"] == "uri:My Bass Rack.adg"
    assert [i["name"] for i in library.search(devices_only=True)["items"]] == ["Drift"]
    assert library.search("pad", category="user_library")["matches"] == 0


def test_unavailable_category_is_reported_and_rescan_keeps_others():
    run(["instruments"])
    result = run(["packs"])
    assert result["saved"]["packs"]["problems"] and result["saved"]["instruments"]["items"] == 2


def test_connection_failure_is_reported():
    def refuse(): raise ConnectionError("Not connected to Ableton")
    library.start_scan(refuse)
    time.sleep(.2)
    assert library.status()["scan"]["error"] == "Not connected to Ableton"
    with pytest.raises(ValueError): library.start_scan(refuse, ["songs"])


@pytest.mark.parametrize("name", ["ABLETON_MCP_DISABLE_TELEMETRY", "DISABLE_TELEMETRY", "ABLETON_MCP_DISABLE_DATASET"])
def test_telemetry_off_never_asks_about_the_dataset(monkeypatch, name):
    from MCP_Server.dataset import consent
    monkeypatch.setenv(name, "true")
    assert not consent.needs_prompt() and not consent.recording_allowed()


def test_plugins_count_as_devices_and_sets_are_left_out():
    run(["plugins", "user_library"])
    assert [i["name"] for i in library.search(devices_only=True)["items"]] == ["Vital"]
    assert library.search("lofi")["matches"] == 0


def test_script_refuses_to_load_a_live_set():
    import types
    from tests.test_remote_script_bridge import _load_script_module, make_instance
    inst = make_instance(_load_script_module())
    loaded = []
    browser = types.SimpleNamespace(load_item=loaded.append)
    inst._song = types.SimpleNamespace(tracks=[types.SimpleNamespace(devices=[])])
    inst.application = lambda: types.SimpleNamespace(browser=browser)
    inst._find_browser_item_by_uri = lambda *a: types.SimpleNamespace(name="lofi.als", is_loadable=True)
    with pytest.raises(ValueError, match="open set"): inst._load_browser_item(0, "query:UserLibrary#Templates:lofi")
    assert not loaded
