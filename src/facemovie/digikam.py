"""Read-only access to a digiKam SQLite database: people, face regions, file paths."""
from __future__ import annotations

import configparser
import os
import re
import sqlite3
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path


class DigikamError(Exception):
    pass


@dataclass
class Face:
    path: str           # absolute path to the photo
    date: str           # creation date, ISO text from digiKam (may be "")
    rect: tuple         # (x, y, w, h) in the displayed (EXIF-rotated) image


# ---------------------------------------------------------------- locating the DB

def _config_candidates() -> list[Path]:
    home = Path.home()
    c = []
    if os.environ.get("XDG_CONFIG_HOME"):
        c.append(Path(os.environ["XDG_CONFIG_HOME"]) / "digikamrc")
    c.append(home / ".config" / "digikamrc")                          # Linux
    c.append(home / "Library" / "Preferences" / "digikamrc")          # macOS
    if os.environ.get("LOCALAPPDATA"):
        c.append(Path(os.environ["LOCALAPPDATA"]) / "digikamrc")       # Windows
    return c


def find_database() -> Path:
    """Locate digikam4.db from digiKam's own settings file."""
    for cfg in _config_candidates():
        if not cfg.is_file():
            continue
        cp = configparser.RawConfigParser(strict=False, interpolation=None)
        cp.optionxform = str
        try:
            cp.read(cfg, encoding="utf-8")
        except configparser.Error:
            continue
        if not cp.has_section("Database Settings"):
            continue
        s = cp["Database Settings"]
        dbtype = s.get("Database Type", "QSQLITE")
        if dbtype != "QSQLITE":
            raise DigikamError(f"{cfg}: database type {dbtype} is not supported (only SQLite)")
        name = s.get("Database Name", "").strip()
        if name:
            p = Path(os.path.expanduser(name))
            p = p / "digikam4.db" if p.suffix != ".db" else p
            if p.is_file():
                return p
    raise DigikamError("could not find digiKam's database (digikam4.db); pass --db /path/to/digikam4.db")


def connect(db: Path) -> sqlite3.Connection:
    """Open digiKam's database strictly read-only (never writes).

    mode=ro sees everything digiKam has saved, including changes still in the -wal file when
    digiKam uses WAL mode, and waits briefly if digiKam is mid-write.  If that can't open (e.g. a
    WAL database in a folder we can't write the -shm index to), fall back to immutable=1, which
    reads the main file only and may miss the most recent changes."""
    base = "file:" + urllib.parse.quote(str(Path(db).resolve()))
    if not Path(db).is_file():
        raise DigikamError(f"database not found: {db}")
    try:
        con = sqlite3.connect(base + "?mode=ro", uri=True, timeout=30)
        con.execute("select count(*) from sqlite_master").fetchone()
        return con
    except sqlite3.OperationalError as e:
        print(f"facemovie: read-only open failed ({e}); reading the main file only, "
              "recent digiKam changes may be missing", file=sys.stderr)
        return sqlite3.connect(base + "?immutable=1", uri=True)


# ---------------------------------------------------------------- album roots → real paths

def _mounts() -> list[tuple[str, str]]:
    """(device, mountpoint) pairs on Linux; empty elsewhere."""
    out = []
    try:
        with open("/proc/self/mounts") as f:
            for line in f:
                dev, mnt = line.split()[:2]
                out.append((os.path.realpath(dev) if dev.startswith("/") else dev, mnt.replace("\\040", " ")))
    except OSError:
        pass
    return out


def _uuid_mountpoints(uuid: str) -> list[str]:
    dev = Path("/dev/disk/by-uuid") / uuid
    if not dev.exists():
        return []
    real = os.path.realpath(dev)
    return [m for d, m in _mounts() if d == real]


def root_candidates(identifier: str, specific: str) -> list[str]:
    """Possible absolute paths for a digiKam album root.

    digiKam stores an identifier (volumeid:?uuid=..., volumeid:?path=..., networkshareid:?mountpath=...)
    plus a path that is relative to that volume's mount point."""
    q = urllib.parse.parse_qs(identifier.split("?", 1)[1] if "?" in identifier else "")
    rel = specific.lstrip("/")
    cands = []
    for uuid in q.get("uuid", []):
        cands += [os.path.join(m, rel) for m in _uuid_mountpoints(uuid)]
    for p in q.get("path", []) + q.get("mountpath", []):
        cands.append(os.path.join(p, rel))
    cands.append(specific)  # older/simple roots store the absolute path
    seen, out = set(), []
    for c in cands:
        c = os.path.normpath(c)
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def album_roots(con: sqlite3.Connection, remap: dict[str, str] | None = None) -> dict[int, str]:
    roots = {}
    for rid, label, ident, specific in con.execute("select id, label, identifier, specificPath from AlbumRoots"):
        cands = root_candidates(ident or "", specific or "")
        path = next((c for c in cands if os.path.isdir(c)), cands[0])
        for old, new in (remap or {}).items():
            if path == old or path.startswith(old.rstrip("/") + "/"):
                path = new.rstrip("/") + path[len(old.rstrip("/")):]
        roots[rid] = path
    return roots


# ---------------------------------------------------------------- people + faces

def _tag_paths(con) -> dict[int, str]:
    rows = {tid: (pid, name) for tid, pid, name in con.execute("select id, pid, name from Tags")}
    paths = {}

    def path(tid, depth=0):
        if tid in paths:
            return paths[tid]
        pid, name = rows[tid]
        p = name if (pid not in rows or depth > 50) else path(pid, depth + 1) + "/" + name
        paths[tid] = p
        return p

    for tid in rows:
        path(tid)
    return paths


def list_people(con) -> list[tuple[str, int]]:
    """(tag path, confirmed face count), most faces first."""
    paths = _tag_paths(con)
    rows = con.execute("""select p.tagid, count(*) from ImageTagProperties p join Images i on i.id = p.imageid
                          where p.property = 'tagRegion' and i.status = 1 group by p.tagid""").fetchall()
    return sorted(((paths.get(t, str(t)), n) for t, n in rows), key=lambda r: (-r[1], r[0]))


def resolve_person(con, person: str) -> int:
    """Accept a plain name ('Jane Doe') or a tag path ('People/Jane Doe')."""
    paths = _tag_paths(con)
    with_faces = {t for (t,) in con.execute("select distinct tagid from ImageTagProperties where property='tagRegion'")}
    exact = [t for t, p in paths.items() if p == person]
    named = [t for t, p in paths.items() if p.rsplit("/", 1)[-1] == person]
    for group in (exact, [t for t in named if t in with_faces], named):
        if len(group) == 1:
            return group[0]
        if len(group) > 1:
            opts = ", ".join(sorted(paths[t] for t in group))
            raise DigikamError(f"{person!r} matches several tags ({opts}); use the full tag path")
    raise DigikamError(f"no person tag named {person!r} (names are exact; try --list-people)")


_RECT = re.compile(r'(\w+)="(-?\d+)"')


def faces(con, tagid: int, roots: dict[int, str]) -> list[Face]:
    sql = """select a.albumRoot, a.relativePath, i.name, ii.creationDate, p.value
             from ImageTagProperties p join Images i on i.id = p.imageid
             join Albums a on a.id = i.album left join ImageInformation ii on ii.imageid = i.id
             where p.tagid = ? and p.property = 'tagRegion' and i.status = 1
             order by ii.creationDate"""
    out = []
    for root, rel, name, date, value in con.execute(sql, (tagid,)):
        m = dict(_RECT.findall(value or ""))
        if not {"x", "y", "width", "height"} <= m.keys():
            continue
        path = os.path.join(roots.get(root, ""), (rel or "/").lstrip("/"), name)
        out.append(Face(os.path.normpath(path), date or "",
                        (int(m["x"]), int(m["y"]), int(m["width"]), int(m["height"]))))
    return out


def read_list(path: str) -> list[Face]:
    """Pre-exported list: 'path | date | orientation | width | height | <rect .../>' per line."""
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        f = [s.strip() for s in line.split("|")]
        m = dict(_RECT.findall(f[-1]))
        out.append(Face(f[0], f[1], (int(m["x"]), int(m["y"]), int(m["width"]), int(m["height"]))))
    return out


def write_list(path: str, items: list[Face]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for f in items:
            x, y, w, h = f.rect
            fh.write(f'{f.path} | {f.date} | | | | <rect x="{x}" y="{y}" width="{w}" height="{h}"/>\n')


if __name__ == "__main__":  # tiny debug aid: python -m facemovie.digikam
    db = find_database(); print(db, file=sys.stderr)
    with connect(db) as c:
        for p, n in list_people(c):
            print(n, p)
