import pytest


@pytest.fixture(autouse=True)
def no_musicbrainz(monkeypatch, request):
    """Tests never reach musicbrainz.org: MusicBrainz knows nothing unless a test says what it answers."""
    if "musicbrainz_web" in request.keywords:
        return
    from velvet_align import musicbrainz

    monkeypatch.setattr(musicbrainz.Client, "get", lambda self, path, query: None)
