import pytest

from motionlab.sport.store import Store


def test_local_documents(tmp_path):
    db = Store(tmp_path)
    outside = tmp_path / "mine.mkv"
    outside.touch()
    key = db.put("history", {"path": str(outside), "name": "Имя"})
    assert db.items("history")[0]["name"] == "Имя"
    db.path("media", key).touch()
    db.remove("history", key)
    assert outside.exists() and not db.path("media", key).exists()
    with pytest.raises(ValueError):
        db.remove("history", "../mine")
    with pytest.raises(ValueError):
        db.put("profiles", {"height": float("nan")})
