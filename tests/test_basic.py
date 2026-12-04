import os
import sqlite3

import numpy as np
import pytest

from facemovie import align, cli, digikam, render


def test_parse_color():
    assert render.parse_color("pink") == (203, 192, 255)
    assert render.parse_color("#00ff00") == (0, 255, 0)
    assert render.parse_color("0000FF") == (255, 0, 0)
    with pytest.raises(ValueError):
        render.parse_color("not-a-colour")


def test_slugify():
    assert cli.slugify("Jane Q. Doe") == "jane-q-doe"
    assert cli.slugify("***") == "facemovie"


def test_date_filter():
    assert cli._date_ok("2023-05-01T10:00", "2023", None)
    assert not cli._date_ok("2022-12-31T10:00", "2023", None)
    assert cli._date_ok("2024-12-31T10:00", None, "2024")
    assert not cli._date_ok("2025-01-01T00:00", None, "2024")


def test_reject():
    rect = (100, 100, 200, 200)                 # face size 200
    shape = (1000, 1000, 3)
    frontal = (np.array([160.0, 180.0]), np.array([240.0, 180.0]))   # spacing 80 = 0.40
    profile = (np.array([190.0, 180.0]), np.array([210.0, 180.0]))   # spacing 20 = 0.10
    edge = (np.array([2.0, 180.0]), np.array([82.0, 180.0]))         # eye 2px from the edge
    assert align.reject(shape, frontal, rect) is None
    assert align.reject(shape, None, rect) == "no eyes detected"
    assert align.reject(shape, profile, rect).startswith("profile")
    assert align.reject(shape, edge, rect).startswith("eye at photo edge")


def test_transform_puts_eyes_on_line():
    rect = (100, 100, 200, 200)
    eyes = (np.array([160.0, 190.0]), np.array([240.0, 170.0]))     # tilted
    M, _ = align.transform(eyes, rect, 720)
    mid = (eyes[0] + eyes[1]) / 2
    x, y = M @ np.array([mid[0], mid[1], 1.0])
    assert abs(x - 360) < 1e-6 and abs(y - 720 * align.EYE_LINE) < 1e-6
    r = M @ np.array([*eyes[0], 1.0]); l = M @ np.array([*eyes[1], 1.0])
    assert abs(r[1] - l[1]) < 1e-6                                    # eyes level after alignment


def test_root_candidates():
    c = digikam.root_candidates("volumeid:?path=%2Fmnt%2Fpics", "/2024")
    assert "/mnt/pics/2024" in c
    c = digikam.root_candidates("networkshareid:?mountpath=/srv/share", "/")
    assert "/srv/share" in c


def _fake_db(path, photo_dir):
    con = sqlite3.connect(path)
    con.executescript("""
      create table AlbumRoots (id integer primary key, label text, status int, type int, identifier text, specificPath text);
      create table Albums (id integer primary key, albumRoot int, relativePath text);
      create table Images (id integer primary key, album int, name text, status int);
      create table ImageInformation (imageid integer primary key, creationDate text);
      create table Tags (id integer primary key, pid int, name text);
      create table ImageTagProperties (imageid int, tagid int, property text, value text);
    """)
    con.execute("insert into AlbumRoots values (1,'pics',0,1,?,'/')",
                ("volumeid:?path=" + str(photo_dir).replace("/", "%2F"),))
    con.execute("insert into Albums values (1,1,'/2024')")
    con.executemany("insert into Images values (?,?,?,1)", [(1, 1, "a.jpg"), (2, 1, "b.jpg")])
    con.executemany("insert into ImageInformation values (?,?)", [(1, "2024-05-01T10:00:00"), (2, "2023-01-01T10:00:00")])
    con.executemany("insert into Tags values (?,?,?)", [(4, 0, "People"), (10, 4, "Jane Doe"), (11, 4, "Pat"), (13, 0, "Family"), (12, 13, "Pat")])
    rect = '<rect x="10" y="20" width="30" height="40"/>'
    con.executemany("insert into ImageTagProperties values (?,?,?,?)",
                    [(1, 10, "tagRegion", rect), (2, 10, "tagRegion", rect), (1, 11, "tagRegion", rect),
                     (2, 12, "tagRegion", rect), (1, 10, "autodetectedFace", rect)])
    con.commit(); con.close()


def test_digikam_queries(tmp_path):
    photos = tmp_path / "photos"; (photos / "2024").mkdir(parents=True)
    db = tmp_path / "digikam4.db"; _fake_db(db, photos)
    with digikam.connect(db) as con:
        people = dict(digikam.list_people(con))
        assert people == {"People/Jane Doe": 2, "People/Pat": 1, "Family/Pat": 1}
        tag = digikam.resolve_person(con, "Jane Doe")
        faces = digikam.faces(con, tag, digikam.album_roots(con))
        assert [os.path.basename(f.path) for f in faces] == ["b.jpg", "a.jpg"]   # date order
        assert faces[0].path == str(photos / "2024" / "b.jpg")
        assert faces[0].rect == (10, 20, 30, 40)
        with pytest.raises(digikam.DigikamError, match="several"):
            digikam.resolve_person(con, "Pat")                      # People/Pat and Family/Pat
        assert digikam.resolve_person(con, "People/Pat") == 11
        with pytest.raises(digikam.DigikamError, match="no person"):
            digikam.resolve_person(con, "Nobody")


def test_list_roundtrip(tmp_path):
    f = digikam.Face("/x/y.jpg", "2024-01-02T03:04:05", (1, 2, 3, 4))
    p = tmp_path / "faces.txt"
    digikam.write_list(str(p), [f])
    assert digikam.read_list(str(p)) == [f]


def test_connect_sees_uncheckpointed_wal(tmp_path):
    """digiKam in WAL mode: committed changes can sit in the -wal file; we must still see them."""
    db = tmp_path / "digikam4.db"
    w = sqlite3.connect(db)
    w.execute("pragma journal_mode=wal")
    w.execute("pragma wal_autocheckpoint=0")
    w.execute("create table t (x int)")
    w.execute("insert into t values (42)")
    w.commit()                                    # writer stays open, nothing checkpointed
    assert (tmp_path / "digikam4.db-wal").stat().st_size > 0
    with digikam.connect(db) as con:
        assert con.execute("select x from t").fetchall() == [(42,)]
    w.close()


def test_connect_missing_db(tmp_path):
    with pytest.raises(digikam.DigikamError, match="not found"):
        digikam.connect(tmp_path / "nope.db")
