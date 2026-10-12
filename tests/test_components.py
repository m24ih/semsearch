"""Comprehensive unit tests for KRunner Semantic Search storage, config, and D-Bus runner."""

from pathlib import Path
import tempfile

from krunner_semantic.config import Config, detect_device, load_config, save_config
from krunner_semantic.daemon import SemanticRunner, get_file_icon
from krunner_semantic.storage import StorageManager, VECTOR_DIMENSION


def test_detect_device():
    device = detect_device()
    assert device in ("cuda", "cpu")


def test_config_defaults_and_serialization():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "config.toml"
        cfg = load_config(cfg_path)
        assert cfg_path.exists()
        assert cfg.device == "auto"
        assert cfg.max_results == 5
        assert cfg.similarity_threshold == 0.55
        assert cfg.effective_device in ("cuda", "cpu")
        assert cfg.index_hidden_files is False
        assert len(cfg.enabled_presets) > 0
        assert len(cfg.active_exclude_patterns) > 0

        # Mutate and save
        cfg.max_results = 10
        cfg.similarity_threshold = 0.70
        cfg.index_hidden_files = True
        cfg.enabled_presets = ["git"]
        cfg.custom_excludes = [{"pattern": r"\.tmp$", "enabled": True}]
        save_config(cfg, cfg_path)

        reloaded = load_config(cfg_path)
        assert reloaded.max_results == 10
        assert reloaded.similarity_threshold == 0.70
        assert reloaded.index_hidden_files is True
        assert reloaded.enabled_presets == ["git"]
        assert len(reloaded.custom_excludes) == 1
        assert reloaded.custom_excludes[0]["pattern"] == r"\.tmp$"


def test_storage_manager_crud_and_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_storage.db"
        with StorageManager(db_file) as storage:
            # 1. Initially empty
            assert storage.count_files() == 0
            assert storage.count_chunks() == 0

            # 2. Upsert files
            file1 = Path(tmpdir) / "doc1.txt"
            file1.write_text("Alpha content")
            fid1 = storage.upsert_file(file1, mtime=100.0, file_size=13)
            assert fid1 == 1

            file2 = Path(tmpdir) / "doc2.md"
            file2.write_text("Beta content")
            fid2 = storage.upsert_file(file2, mtime=200.0, file_size=12)
            assert fid2 == 2

            # 3. Insert chunks
            vec1 = [0.0] * VECTOR_DIMENSION
            vec1[0] = 1.0  # Unit vector along index 0

            vec2 = [0.0] * VECTOR_DIMENSION
            vec2[1] = 1.0  # Unit vector along index 1 (orthogonal)

            storage.insert_chunks(fid1, [(0, "Chunk for doc1", vec1)])
            storage.insert_chunks(fid2, [(0, "Chunk for doc2", vec2)])

            assert storage.count_files() == 2
            assert storage.count_chunks() == 2

            # 4. Search matching doc1
            matches = storage.search(vec1, limit=5, threshold=0.55)
            assert len(matches) == 1
            assert matches[0]["file_path"] == str(file1.resolve())
            assert matches[0]["score"] >= 0.99
            assert matches[0]["text"] == "Chunk for doc1"

            # 5. Search matching both with threshold 0.0
            matches_all = storage.search(vec1, limit=5, threshold=0.0)
            assert len(matches_all) == 2

            # 6. Delete file1
            deleted = storage.delete_file(file1)
            assert deleted is True
            assert storage.count_files() == 1
            assert storage.count_chunks() == 1

            # doc1 should no longer be found
            assert len(storage.search(vec1, limit=5, threshold=0.55)) == 0


def test_get_file_icon():
    assert get_file_icon("notes.md") == "text-markdown"
    assert get_file_icon("paper.pdf") == "application-pdf"
    assert get_file_icon("main.py") == "text-x-python"
    assert get_file_icon("photo.jpg") == "image-x-generic"


def test_semantic_runner():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "runner.db"
        storage = StorageManager(db_file)
        cfg = Config(db_path=db_file, max_results=5, similarity_threshold=0.5)

        doc = Path(tmpdir) / "thesis.pdf"
        doc.write_text("Quantum computing thesis")
        fid = storage.upsert_file(doc, mtime=300.0, file_size=24)

        target_vec = [0.0] * VECTOR_DIMENSION
        target_vec[5] = 1.0
        storage.insert_chunks(fid, [(0, "Quantum entanglement section", target_vec)])

        class MockEmbedder:
            def embed_query(self, query: str):
                v = [0.0] * VECTOR_DIMENSION
                if "quantum" in query.lower():
                    v[5] = 1.0
                return v

        runner = SemanticRunner(cfg, storage, MockEmbedder())

        # Test actions
        actions = runner.actions()
        assert len(actions) == 3
        assert actions[0][0] == "open"
        assert actions[1][0] == "open_folder"

        # Test prefix matching
        matches = runner.match("sem: quantum mechanics")
        assert len(matches) == 1
        m_id, text, icon, mtype, score, props = matches[0]
        assert text == "thesis.pdf"
        assert icon == "application-pdf"
        assert mtype == 100
        assert score >= 0.99
        assert "urls" in props

        # Test non-match
        assert len(runner.match("sem: biology")) == 0

        # Test short query
        assert len(runner.match("q")) == 0


def test_daemon_indexing_manager_and_dbus_decoupling():
    import json
    import time
    from krunner_semantic.daemon import IndexingManager, SemanticRunner
    from krunner_semantic.embedder import MockEmbedder

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_file = tmp_path / "index.db"
        storage = StorageManager(db_file)
        doc1 = tmp_path / "hello.txt"
        doc1.write_text("Hello world test file for daemon indexing")

        cfg = Config(db_path=db_file, watch_directories=[tmp_path])
        mgr = IndexingManager(cfg, storage, lambda: MockEmbedder(768))

        # 1. Start indexing
        task_id = mgr.start_indexing(str(tmp_path), force=True)
        assert task_id.startswith("task_")

        # 2. Wait for completion
        for _ in range(50):
            tasks = json.loads(mgr.get_tasks_json())
            t = next((x for x in tasks if x["task_id"] == task_id), None)
            if t and t["status"] == "completed":
                break
            time.sleep(0.05)

        assert t is not None
        assert t["status"] == "completed"
        assert t["percent"] == 100
        assert storage.count_files() >= 1

        # 3. Test clear finished
        mgr.clear_finished()
        assert len(json.loads(mgr.get_tasks_json())) == 0


def test_service_files_and_dbus_activation_specs():
    """Verify that systemd user service and D-Bus activation service files exist and are correctly structured."""
    root = Path(__file__).parent.parent

    # 1. D-Bus activation service file
    dbus_service_file = root / "dbus-1" / "services" / "org.kde.krunner_semantic.service"
    assert dbus_service_file.exists(), "dbus-1/services/org.kde.krunner_semantic.service must exist"
    dbus_content = dbus_service_file.read_text(encoding="utf-8")
    assert "[D-BUS Service]" in dbus_content
    assert "Name=org.kde.krunner_semantic" in dbus_content
    assert "SystemdService=krunner-semantic.service" in dbus_content

    # 2. Systemd user unit file
    systemd_unit = root / "systemd" / "user" / "krunner-semantic.service"
    assert systemd_unit.exists(), "systemd/user/krunner-semantic.service must exist"
    systemd_content = systemd_unit.read_text(encoding="utf-8")
    assert "[Unit]" in systemd_content
    assert "[Service]" in systemd_content
    assert "Type=dbus" in systemd_content
    assert "BusName=org.kde.krunner_semantic" in systemd_content
    assert "Nice=10" in systemd_content
    assert "CPUQuota=600%" in systemd_content
    assert "[Install]" in systemd_content
    assert "WantedBy=graphical-session.target" in systemd_content

    # 3. Uninstaller script thoroughness
    uninstall_sh = root / "uninstall.sh"
    assert uninstall_sh.exists(), "uninstall.sh must exist"
    uninstall_content = uninstall_sh.read_text(encoding="utf-8")
    assert "--purge" in uninstall_content
    assert "systemctl --user stop krunner-semantic.service" in uninstall_content
    assert "systemctl --user disable krunner-semantic.service" in uninstall_content
    assert "reset-failed" in uninstall_content
    assert ".local/share/krunner-semantic" in uninstall_content
    assert ".config/krunner-semantic" in uninstall_content

    # 4. Arch ALPM packaging hooks
    alpm_install = root / "packaging" / "arch" / "krunner-semantic-search.install"
    assert alpm_install.exists(), "krunner-semantic-search.install must exist"
    alpm_content = alpm_install.read_text(encoding="utf-8")
    assert "pre_remove()" in alpm_content
    assert "post_remove()" in alpm_content
    assert "pkill" in alpm_content

    pkgbuild = root / "packaging" / "arch" / "PKGBUILD"
    assert "install=krunner-semantic-search.install" in pkgbuild.read_text(encoding="utf-8")


def test_custom_trigger_prefix_and_matching():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_file = tmp_path / "index.db"
        storage = StorageManager(db_file)

        doc = tmp_path / "notes.txt"
        doc.write_text("Quantum computing algorithms")
        fid = storage.upsert_file(doc, mtime=100.0, file_size=30)
        vec = [0.0] * VECTOR_DIMENSION
        vec[3] = 1.0
        storage.insert_chunks(fid, [(0, "Quantum computing algorithms", vec)])

        class MockEmbedder:
            def embed_query(self, query: str):
                v = [0.0] * VECTOR_DIMENSION
                if "quantum" in query.lower():
                    v[3] = 1.0
                return v

        # 1. Custom prefix "ai:"
        cfg = Config(
            db_path=db_file,
            trigger_prefix="ai:",
            require_prefix=True,
        )
        runner = SemanticRunner(cfg, storage, MockEmbedder())

        # Config method return
        dbus_cfg = runner.config_dict()
        assert dbus_cfg["TriggerWords"].value == ["ai"]
        assert "ai:" in dbus_cfg["MatchRegex"].value

        # Matches with "ai: quantum"
        matches = runner.match("ai: quantum")
        assert len(matches) == 1
        assert matches[0][1] == "notes.txt"

        # Does not match with old prefix "sem: quantum" when require_prefix=True
        assert len(runner.match("sem: quantum")) == 0

        # Does not match query without prefix when require_prefix=True
        assert len(runner.match("quantum")) == 0

        # Matches without prefix when require_prefix=False
        cfg.require_prefix = False
        assert len(runner.match("quantum")) == 1

        # Test reload_config
        cfg_file = tmp_path / "config.toml"
        cfg.trigger_prefix = "find:"
        save_config(cfg, cfg_file)
        import krunner_semantic.daemon
        orig_load = krunner_semantic.daemon.load_config
        try:
            krunner_semantic.daemon.load_config = lambda *args: cfg
            assert runner.reload_config() is True
            assert runner.config.trigger_prefix == "find:"
        finally:
            krunner_semantic.daemon.load_config = orig_load


def test_launcher_dispatch(monkeypatch):
    from krunner_semantic.launcher import open_krunner

    called_cmds = []

    def mock_run(cmd, *args, **kwargs):
        called_cmds.append(cmd)
        class DummyProcess:
            returncode = 0
        return DummyProcess()

    import subprocess
    monkeypatch.setattr(subprocess, "run", mock_run)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    # Standard query
    res = open_krunner(query="sem: search term")
    assert res is True
    assert any("org.kde.krunner" in c and "query" in c and "sem: search term" in c for c in called_cmds)

    # Exclusive query (single runner mode)
    called_cmds.clear()
    res_exc = open_krunner(exclusive=True)
    assert res_exc is True
    assert any("displaySingleRunner" in c and "krunner_semantic" in c for c in called_cmds)


