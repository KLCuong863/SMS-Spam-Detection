from spam_detection.retrain_watcher import check_and_retrain_once, incoming_fingerprint
from spam_detection.train import _notify_api_reload


def test_incoming_watcher_lifecycle(tmp_path):
    inc_dir = tmp_path / "incoming"
    inc_dir.mkdir()
    state_path = tmp_path / "watch_state.json"

    # Empty incoming dir -> idle
    fp, files = incoming_fingerprint(inc_dir)
    assert fp is None
    assert files == []
    idle = check_and_retrain_once(inc_dir, state_path, runner=lambda _url: 0)
    assert idle["action"] == "idle"

    # Drop a new labeled CSV -> triggers runner once
    drop_file = inc_dir / "batch_01.csv"
    drop_file.write_text("label,text\nham,Hello there\nsmishing,Verify bank http://a.b\n", "utf-8")
    calls: list[str | None] = []

    def ok_runner(url: str | None) -> int:
        calls.append(url)
        return 0

    first = check_and_retrain_once(
        inc_dir, state_path, reload_api_url="http://localhost:8001", runner=ok_runner
    )
    assert first["action"] == "retrained"
    assert first["files"] == ["batch_01.csv"]
    assert calls == ["http://localhost:8001"]

    # Same unchanged file -> skipped
    second = check_and_retrain_once(inc_dir, state_path, runner=ok_runner)
    assert second["action"] == "skipped"
    assert len(calls) == 1

    # Failed training run must NOT mark new file as processed
    drop_file.write_text("label,text\nspam,WIN CASH NOW 1000\n", "utf-8")
    failed = check_and_retrain_once(inc_dir, state_path, runner=lambda _url: 1)
    assert failed["action"] == "failed"

    retry = check_and_retrain_once(inc_dir, state_path, runner=ok_runner)
    assert retry["action"] == "retrained"
    assert len(calls) == 2


def test_notify_api_reload_unreachable_is_non_fatal():
    res = _notify_api_reload("http://127.0.0.1:1", timeout=0.2)
    assert res["triggered"] is True
    assert res["ok"] is False
    assert "error" in res
