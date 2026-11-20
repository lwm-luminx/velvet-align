import pytest


@pytest.fixture(autouse=True)
def no_musicbrainz(monkeypatch, request):
    """Tests never reach musicbrainz.org: MusicBrainz knows nothing unless a test says what it answers."""
    if "musicbrainz_web" in request.keywords:
        return
    from velvet_align import musicbrainz

    monkeypatch.setattr(musicbrainz.Client, "get", lambda self, path, query: None)


@pytest.fixture(autouse=True)
def velvet_folders(monkeypatch, tmp_path):
    """Velvet Display's folders (Lyrics, Lyrics Requests, Lyrics Cache, Timing) live in the test's own folder, so a
    test never leaves requests for the real Velvet Display or waits for it to answer."""
    from velvet_align import cli, proxy

    root = tmp_path / "Velvet Display"
    monkeypatch.setattr(cli, "default_folder", lambda name: root / name)
    monkeypatch.setattr(proxy.Proxy, "wait", lambda self, timeout, stall=120.0, poll=10.0: None)
