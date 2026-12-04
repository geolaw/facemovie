"""Command line: facemovie "Person Name" [options]"""
from __future__ import annotations

import argparse
import os
import re
import sys

import cv2

from . import __version__, align, digikam, imageio, model, render


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "facemovie"


def _remap(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise argparse.ArgumentTypeError(f"--root-map wants OLD=NEW, got {it!r}")
        old, new = it.split("=", 1)
        out[old] = new
    return out


def build_parser():
    ap = argparse.ArgumentParser(
        prog="facemovie",
        description="Make a Picasa-style face movie of one person from digiKam face tags.",
        epilog='examples:\n  facemovie --list-people\n  facemovie "Jane Doe" --bgblur --music song.mp3',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("person", nargs="?", help="person's name (or tag path) as tagged in digiKam")
    ap.add_argument("outdir", nargs="?", help="output folder (default: ./<person-name>)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    src = ap.add_argument_group("input")
    src.add_argument("--db", help="digiKam database file (default: found from digiKam's settings)")
    src.add_argument("--list-people", action="store_true", help="show tagged people with face counts, then exit")
    src.add_argument("--root-map", action="append", metavar="OLD=NEW",
                     help="rewrite a collection path (e.g. a share mounted elsewhere); repeatable")
    src.add_argument("--from-list", metavar="FILE", help="use a pre-exported face list instead of the database")
    src.add_argument("--model", help="YuNet face model .onnx (default: digiKam's copy, else downloaded once)")

    sel = ap.add_argument_group("photo selection")
    sel.add_argument("--min-eye-ratio", type=float, default=0.17,
                     help="eye spacing / face size below this counts as a profile and is skipped (default 0.17)")
    sel.add_argument("--min-edge", type=float, default=0.25,
                     help="skip if an eye is closer to the photo edge than this x eye spacing (default 0.25)")
    sel.add_argument("--keep-all", action="store_true", help="don't skip profiles or cut-off faces")
    sel.add_argument("--since", help="only photos from this date on (YYYY or YYYY-MM-DD)")
    sel.add_argument("--until", help="only photos up to this date (YYYY or YYYY-MM-DD)")

    look = ap.add_argument_group("look")
    look.add_argument("--size", type=int, default=720, help="frame width/height in pixels (default 720)")
    look.add_argument("--bgcolor", default="black", help="fill colour where the photo doesn't cover the frame")
    look.add_argument("--bgblur", type=float, nargs="?", const=14, default=0,
                      help="fill with a blurred, dimmed copy of the photo instead (optional strength, default 14)")
    look.add_argument("--no-date", action="store_true", help="don't print the year-month on each frame")

    vid = ap.add_argument_group("video")
    vid.add_argument("--fps", type=int, default=30)
    vid.add_argument("--hold", type=int, default=10, help="frames each photo stays still (default 10)")
    vid.add_argument("--fade", type=int, default=8, help="frames of cross-fade between photos (default 8)")
    vid.add_argument("--music", help="soundtrack audio file (looped if short, trimmed and faded at the end)")
    vid.add_argument("--music-fade", type=float, default=3.0, help="seconds of fade-out (default 3)")
    vid.add_argument("--name", help="video file name without .mp4 (default: <person>-facemovie)")
    vid.add_argument("--frames-only", action="store_true", help="write aligned frames but no video")
    return ap


def _date_ok(date, since, until):
    d = (date or "")[:10]
    if since and d < since:
        return False
    if until and d[:len(until)] > until:
        return False
    return True


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        bg = render.parse_color(a.bgcolor)
        remap = _remap(a.root_map)
    except (ValueError, argparse.ArgumentTypeError) as e:
        ap.error(str(e))

    # ---- gather faces (before touching any output folder)
    try:
        if a.from_list:
            if not (a.person or a.outdir):
                ap.error("--from-list needs an output folder")
            outdir = a.outdir or a.person
            items = digikam.read_list(a.from_list)
            base = slugify(os.path.basename(os.path.normpath(outdir)))
        else:
            db = a.db or digikam.find_database()
            with digikam.connect(db) as con:
                if a.list_people:
                    for name, n in digikam.list_people(con):
                        print(f"{n:6d}  {name}")
                    return 0
                if not a.person:
                    ap.error("give a person's name (see --list-people)")
                tag = digikam.resolve_person(con, a.person)
                items = digikam.faces(con, tag, digikam.album_roots(con, remap))
            base = slugify(a.person.rsplit("/", 1)[-1])
            outdir = a.outdir or base
        model_path = model.find_model(a.model)
    except (digikam.DigikamError, FileNotFoundError, RuntimeError) as e:
        print(f"facemovie: {e}", file=sys.stderr)
        return 2

    items = sorted((f for f in items if _date_ok(f.date, a.since, a.until)), key=lambda f: f.date)
    if not items:
        print("facemovie: no tagged faces to use", file=sys.stderr)
        return 2
    missing = [f.path for f in items if not os.path.isfile(f.path)]
    if len(missing) == len(items):
        print(f"facemovie: none of the photos exist, e.g. {missing[0]}\n"
              "  (collection moved or mounted elsewhere? use --root-map OLD=NEW)", file=sys.stderr)
        return 2

    # ---- prepare output
    frames_dir, skipped_dir = os.path.join(outdir, "frames"), os.path.join(outdir, "skipped")
    for d in (frames_dir, skipped_dir):
        os.makedirs(d, exist_ok=True)
        for fn in os.listdir(d):  # start clean so frames from an earlier run can't leak in
            if fn.endswith(".jpg"):
                os.remove(os.path.join(d, fn))
    digikam.write_list(os.path.join(outdir, "faces.txt"), items)

    det = align.detector(model_path)
    kept = []
    with open(os.path.join(outdir, "skipped.tsv"), "w", encoding="utf-8") as log:
        for i, f in enumerate(items):
            try:
                img = imageio.load(f.path)
            except Exception as e:  # unreadable / missing file
                log.write(f"{i:04d}\t{f.date[:10]}\t{f.path}\tcannot read: {e}\n")
                print(f"{i + 1}/{len(items)} {os.path.basename(f.path)} SKIP: cannot read ({e})", file=sys.stderr)
                continue
            eyes = align.find_eyes(img, f.rect, det)
            why = None if a.keep_all else align.reject(img.shape, eyes, f.rect, a.min_eye_ratio, a.min_edge)
            fr = align.render_frame(img, eyes, f.rect, a.size, bg, a.bgblur)
            if not a.no_date and f.date:
                align.label(fr, f.date[:7])
            out = os.path.join(skipped_dir if why else frames_dir, f"{i:04d}.jpg")
            cv2.imwrite(out, fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if why:
                log.write(f"{i:04d}\t{f.date[:10]}\t{f.path}\t{why}\n")
            else:
                kept.append(out)
            print(f"{i + 1}/{len(items)} {f.date[:10]} {os.path.basename(f.path)}"
                  f"{'  SKIP: ' + why if why else ''}", flush=True)
    print(f"kept {len(kept)}, skipped {len(items) - len(kept)} (see {os.path.join(outdir, 'skipped.tsv')})")
    if not kept:
        return 1
    if a.frames_only:
        return 0
    mp4 = os.path.join(outdir, f"{a.name or base + '-facemovie'}.mp4")
    try:
        dur = render.write_video(kept, mp4, a.size, a.fps, a.hold, a.fade, a.music, a.music_fade)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"facemovie: {e}", file=sys.stderr)
        return 2
    print(f"wrote {mp4} ({dur:.1f} s{', music: ' + os.path.basename(a.music) if a.music else ''})")
    return 0
