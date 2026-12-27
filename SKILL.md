---
name: year-recap
description: Makes a 13-second "year recap" reel from a person's own clips - they walk into a framed picture, their photos and videos of the year fly past, and the year rolls over (2026 → 2027). Use for a year recap, New Year reel or "2026 → 2027" transition, for "итоги года", "ролик года", "рилс про год", and when someone sends a folder of photos and videos for such a reel. No After Effects or other editor is needed.
---

# Year recap reel

The result is one MP4: 1080×1920, 30 fps, 13.3 seconds. On white, a person seen from behind stands beside "0/365 · 2026". A framed picture opens in front of them and grows until it fills the screen, 32 cards with about 100 moments of the year fly past the camera, the counter runs to 365/365 and the 6 rolls up while the 7 arrives.

One script does everything: `python3 ${CLAUDE_SKILL_DIR}/scripts/recap.py` (that is `scripts/recap.py` next to this file). Your part is to choose the main clip and the moments, look at the check pictures and fix what looks wrong. Talk to the person in their language and keep the machinery out of the conversation.

## 1. What the person gives

- **Main clip.** One person filmed from behind who walks away from the camera, ideally towards something worth seeing: a window, the sea, a street. 14 seconds or more; 8 to 13 seconds also works and gets slowed down. Upright, the figure not hidden behind furniture in the first 5 seconds. A phone that stands still gives the cleanest result.
- **30 to 50 photos and videos of the year.** With 40 files nothing repeats on screen at the same time, with 20 it happens now and then, below 12 all the time. Vertical ones fit best.
- **If they like:** music (a file they may use), other years, another line instead of "A NEW BEGINNING", 2 seconds of the main place without the person.

If the main clip or the photos are missing, ask for them once, in one message, with the hints above. Otherwise start. In chat a message carries at most 20 files, so people send several messages or a ZIP; with a connected folder or in Claude Code the folder's path is enough.

A photo from behind can replace the main clip when there is no suitable video.

## 2. Prepare the computer

```
python3 scripts/recap.py setup
```

Installs missing Python packages from PyPI into `~/.year-recap` and unpacks the two models that came with the template: one cuts out the person, the other repairs the background behind them. Run it once per computer or session. Nothing else needs the internet.

It should print "ready" for both. If "repair of the background" says "simple version", this is the small package without the second model (skill uploads are limited in size) and its download was blocked. Take the full template and work from that folder: `git clone --depth 1 https://github.com/Alexmartyshev/year-recap`. If that is blocked too, go on: the reel works, only the place where the person stood can look smeared in the first five seconds; an empty-place shot (`--empty`) helps.

If the packages cannot be installed either, the person has switched the internet off for Claude's code. Ask them to turn on Settings › Capabilities › "Use the internet while making files" and to start a new chat.

## 3. Look through the files

```
python3 scripts/recap.py look --work WORK --media FOLDER [MORE FILES OR FOLDERS]
```

`WORK` is a new folder for working files; it needs about 1 GB. The command lists every file with a number and its date, and writes contact sheets to `WORK/look`. **Open every sheet** and note:

- the number of the main clip, and the second where it should start;
- files that lie on their side;
- moments to avoid: blurred, awkward or unflattering frames, screens with messages, documents, tickets, bank cards;
- files from another year (see the dates). Leave them out unless the person wants them, and mention it.

If it is unclear which clip is the main one, ask.

## 4. Plan

```
python3 scripts/recap.py plan --work WORK --main 26 --skip 1,2 --turn 36:270 --only 10:1.1,5.6 --crop 35:2.4,0.62,0.52
```

| Option | Meaning |
|---|---|
| `--main 26` or `--main 26@1.5-` | main clip by number, name or path; the start and end in seconds are optional |
| `--main 50@0-7.2 51@4.8-` | two clips joined; cut where the picture is similar, for example as the camera passes the shoulder |
| `--skip 1,2` | files to leave out |
| `--turn 36:270` | turn a sideways file clockwise by 90, 180 or 270 degrees |
| `--only 10:1.1,5.6` | use exactly these seconds of a file |
| `--crop 35:2.4,0.62,0.52` | come closer: zoom, then the centre from left and from top (0 to 1) |
| `--from 2026 --to 2027 --subtitle "..."` | texts; Latin and Cyrillic work, `--subtitle ""` removes the line |
| `--music FILE --music-from 12` | track and the second it starts from; `--music no` for silence |
| `--format 4:5` | also 1:1, 4:3, 16:9; 9:16 is the default |
| `--mirror yes`, `--side right` | flip the main clip; put the person in the right corner |
| `--empty FILE` | photo or video of the same place without the person |
| `--cutout no` | no figure in front of the frame; the clip simply fills it |

Moments are chosen automatically and laid out by shooting date, so correct only what you saw on the sheets. Everything is stored in `WORK/plan.json`, which you may also edit.

## 5. Make it

```
nohup python3 scripts/recap.py make --work WORK --out "Year recap.mp4" > WORK/log.txt 2>&1 &
```

It takes about 12 to 15 minutes on two processor cores, so run it in the background and read the log from time to time. Where background jobs are not possible, add `--budget 240` and repeat the same command while it ends with code 3. An interrupted run continues where it stopped, and after a change only what depends on it is redone.

## 6. Check before you send it

Open `WORK/check_main.jpg` (rows: clip, cut-out, empty place) and `WORK/check_reel.jpg`.

| What you see | What to do |
|---|---|
| a bag, chair or second person sticks to the cut-out, or a leg is missing behind furniture | start the main clip a little later or earlier (`--main 26@1.5-`); ask for another clip if it stays |
| smears or half a sofa where the person stood | small ones vanish behind the cards and the year; for large ones ask for 2 seconds of the empty place and use `--empty` |
| the person covers the year at the start | `--side right` or `--side left` |
| a card shows a sideways picture, a cut-off head, an awkward moment | `--turn`, `--crop`, `--only` or `--skip` |
| "slowed down to" below 60% in the log | tell the person that a longer main clip would look better |

`python3 scripts/recap.py still --work WORK 0,50,120` draws single frames at full size, for example after changing a text. Fix what is clearly wrong, run `make` again, then send. Two rounds are enough; after that let the person decide.

## 7. Hand over

Send the MP4 with two or three sentences: what is in it, what you left out and why, and one thing they can change (moments, music, line of text). Then remove the working files with `python3 scripts/recap.py clean --work WORK`; the originals are never touched.

Credits and licences of the fonts and models are in `assets/CREDITS.txt`; read them out if the person wants to sell or publish the template itself.

## Rules

- Use only what the person sent, and tell them if a file could not be read.
- Do not change faces, bodies or clothes. The cut-out only moves the person in front of their own picture.
- Music: the person's own file or a track they are allowed to use. Do not take the sound of someone else's reel.
- The other people in the clips are private: do not guess who they are, and mention it if a moment looks too personal for a public reel.
