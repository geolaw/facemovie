# facemovie

Make a **Picasa-style "face movie"** of one person from the faces you've tagged in
[digiKam](https://www.digikam.org/). Every photo is rotated, scaled and shifted so the
person's eyes land in the same place, then the photos are cross-faded in date order, so
you watch them grow up while the face stays put.

Picasa did this ("Face Movie", Picasa 3.8). digiKam is excellent at finding and naming
faces but has no face movie, so this tool reads digiKam's database and builds one.

<!-- Add a short GIF here made from photos you're happy to publish. -->

## What it does

- Reads digiKam's database **read-only**. It never writes to the database or your photos,
  and works while digiKam is open, including in WAL mode.
- Uses the confirmed face regions you tagged in digiKam, plus the photo dates.
- Finds the eyes with OpenCV's YuNet face detector (the same model digiKam uses) and
  aligns each photo on them. The zoom comes from the face box, so side-on shots don't
  blow up.
- **Skips photos that don't show both eyes**: profiles, and faces cut off by the photo
  edge. They're saved to `skipped/` with the reason, so you can check.
- Optional **blurred background** or a solid **background colour** where the photo doesn't
  fill the frame.
- Optional **music** (looped if it's short, trimmed and faded out at the end).
- Reads JPEG, PNG, TIFF, WebP and **iPhone HEIC**.

## Requirements

- **digiKam** with faces tagged for the person (People → name some faces → let it
  recognise the rest, then confirm). Only the SQLite database type is supported, which is
  digiKam's default.
- **Python 3.9+**
- **ffmpeg** on your `PATH` (writes the video; also decodes HEIC if `pillow-heif` isn't
  installed)
- Python packages: `opencv-python-headless`, `numpy`, `pillow`, and optionally
  `pillow-heif` for HEIC

## Install

Pick **one** of these.

### A. pipx or uv (recommended)

These install the `facemovie` command into its own isolated environment, so nothing
clashes with your system Python:

```sh
pipx install "facemovie[heic] @ git+https://github.com/geolaw/facemovie"
# or
uv tool install "facemovie[heic] @ git+https://github.com/geolaw/facemovie"
```

You still need `ffmpeg` from your package manager (see below).

### B. pip in a virtual environment (requirements.txt)

```sh
git clone https://github.com/geolaw/facemovie
cd facemovie
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install .            # adds the `facemovie` command to .venv/bin
.venv/bin/facemovie --list-people
```

### C. Your distribution's packages (no pip)

Install the packages below, then run it straight from the cloned folder:

```sh
git clone https://github.com/geolaw/facemovie
cd facemovie
PYTHONPATH=src python3 -m facemovie --list-people
```

| Distribution | Command |
|---|---|
| **Fedora** | `sudo dnf install python3-opencv python3-numpy python3-pillow ffmpeg` |
| **Debian / Ubuntu** | `sudo apt install python3-opencv python3-numpy python3-pil ffmpeg` |
| **Arch / Manjaro** | `sudo pacman -S python-opencv python-numpy python-pillow ffmpeg` |

Notes:

- **Fedora:** the full `ffmpeg` package comes from [RPM Fusion](https://rpmfusion.org/).
  Fedora's own `ffmpeg-free` may not decode iPhone HEIC photos. `python3-opencv` pulls in
  a lot of dependencies (several hundred MB), so options A/B are lighter.
- **OpenCV version:** check it with `python3 -c "import cv2; print(cv2.__version__)"`.
  The face detector needs OpenCV 4.5.4 or newer, and older 4.x releases may not load the
  2023 YuNet model. If you get a model-loading error, use option A or B, which install
  a current OpenCV.
- **HEIC without pip:** distro packages don't include `pillow-heif`, so HEIC is decoded
  through `ffmpeg` instead. It gives the same result.

## Use

```sh
facemovie --list-people                         # who is tagged, with face counts
facemovie "Jane Doe"                            # -> ./jane-doe/jane-doe-facemovie.mp4
facemovie "Jane Doe" --bgblur --music song.mp3  # blurred background + soundtrack
facemovie "Jane Doe" --bgcolor pink --since 2020 --until 2023
```

Names must match digiKam exactly. If two tags share a name (e.g. `People/Pat` and
`Family/Pat`), give the full path.

The output folder holds:

| File | What it is |
|---|---|
| `<name>-facemovie.mp4` | the movie (H.264, plays everywhere) |
| `frames/` | the aligned stills that went into it |
| `skipped/` + `skipped.tsv` | photos left out, and why |
| `faces.txt` | the exact list of photos and face boxes used |

The first run downloads the YuNet face model (about 230 KB, checksum verified) to
`~/.cache/facemovie/`, unless digiKam has already downloaded it.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--bgcolor COLOUR` | black | fill where the photo doesn't cover the frame: a name (`pink`, `lightblue`, `lavender`, …) or `#rrggbb` |
| `--bgblur [N]` | off (14 if given) | fill with a blurred, dimmed copy of the photo instead; higher N is softer |
| `--music FILE` | none | soundtrack: anything ffmpeg can read |
| `--music-fade S` | 3 | seconds of fade-out at the end |
| `--size PX` | 720 | frame width and height |
| `--hold N` / `--fade N` / `--fps N` | 10 / 8 / 30 | frames each photo holds, cross-fade frames, frame rate |
| `--since` / `--until` | all | date range, `YYYY` or `YYYY-MM-DD` |
| `--no-date` | off | don't print year-month on each frame |
| `--min-eye-ratio R` | 0.17 | eye spacing ÷ face size below this counts as a profile and is skipped |
| `--min-edge R` | 0.25 | skip if an eye is closer to the photo edge than R × eye spacing |
| `--keep-all` | off | don't skip anything |
| `--db FILE` | auto | digiKam database; normally found from digiKam's settings |
| `--root-map OLD=NEW` | none | rewrite a collection path, e.g. a share now mounted somewhere else |
| `--model FILE` | auto | use a specific YuNet `.onnx` file |
| `--frames-only` | off | write the aligned frames but no video |

## How it finds your photos

digiKam stores each collection as a volume ID plus a path inside it. `facemovie`
resolves those on Linux (disk UUIDs, path-based roots, network shares). If your
collection has moved, or you're running somewhere else, point it at the new location:

```sh
facemovie "Jane Doe" --root-map /media/olddisk/Pictures=/mnt/photos
```

## Tip: give digiKam a read-only view of your photos

`facemovie` only ever reads. digiKam itself, though, can change files when you use it:
deleting moves photos into a `.dtrash` folder inside the collection, rotating can
rewrite a JPEG, and renaming or drag-and-drop moves files. If the originals are an
archive you don't want touched (a backup, a NAS share, a Google Takeout), point digiKam
at a **read-only bind mount** of the folder instead of the folder itself. Face tagging
still works, because names and face regions are stored in digiKam's own database.

On Linux:

```sh
sudo mkdir -p /mnt/photos-ro
sudo mount --bind -o ro "/path/to/My Photos" /mnt/photos-ro
touch /mnt/photos-ro/test     # should fail: "Read-only file system"
```

To keep it across reboots, add a line to `/etc/fstab`. Write spaces in paths as
`\040`. The `x-systemd.requires-mounts-for` option is only needed if the photos are on a
network share or another mount, and `nofail` keeps boot going if that share is down:

```
/path/to/My\040Photos  /mnt/photos-ro  none  bind,ro,nofail,x-systemd.requires-mounts-for=/path/to  0 0
```

Then run `sudo systemctl daemon-reload` and check with `findmnt --verify`. In digiKam,
add `/mnt/photos-ro` as the collection. When the first-run wizard asks, keep the
database on a local disk, not a network share (SQLite and NFS don't mix), and choose
not to write metadata into files. digiKam warns that the folder isn't writable: that's
expected, so click OK.

## Privacy

Everything runs locally. The only network access is the one-time download of the
open-source face model from OpenCV's model zoo. The `.gitignore` keeps generated movies,
frames and photo lists out of git, so don't commit them by hand either.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -e ".[heic,test]"
.venv/bin/pytest
```

## Licence

MIT. See [LICENSE](LICENSE). The YuNet model is MIT-licensed, from
[opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
