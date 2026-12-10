# 🎙️ LocalScribe

A desktop app that transcribes audio and video with [OpenAI's Whisper](https://github.com/openai/whisper) — running **entirely on your machine**. Transcription never goes through a third-party API: no keys, no uploads.

It has three modes, all sharing the same model and GPU handling:

| Mode | What it transcribes |
|---|---|
| **Files & URLs** | Local audio/video files and links from any site [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports |
| **Course** | A whole online course hosted on Panda Video, module by module |
| **Telegram** | The videos and audios of a Telegram group you belong to — and keeps the videos |

Each mode is also available as a command-line tool for long unattended runs.

Built with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for real GPU acceleration and [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) for a modern interface.

---

## Features

- **Actually uses your GPU.** CUDA is detected at startup, precision is chosen automatically to fit your VRAM, and when the GPU *can't* be used the app tells you exactly why instead of silently crawling along on CPU.
- **Batch processing.** Queue any number of local files and URLs, watch each one's status, and cancel mid-run.
- **Local files and online video.** Drag and drop media onto the window, or paste links from any site [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports. Playlists can be expanded into individual videos.
- **Multiple export formats.** `.txt`, `.srt`, `.vtt` and `.json` — pick any combination.
- **Whole courses.** Point it at a course's `manifest.json`, tick the modules you want and get one Markdown file per lesson plus one per module, ready to feed to an AI assistant. Resumable, with a progress count per module.
- **Telegram groups.** Scan a group to see how many videos, hours and gigabytes it holds, then choose: transcription only, videos only, or both. Topics are supported. Saving-restricted content is skipped by default; an opt-in switch includes it when it is yours to keep.
- **Built for long unattended runs.** The next video downloads while the GPU transcribes the current one, a failed item never stops the batch, network hiccups are retried, and stopped runs resume where they left off.
- **Better technical vocabulary.** A prompt and *hotwords* per mode steer Whisper toward the terms of your subject (tool names, acronyms, jargon).
- **15 languages** with auto-detection, plus optional translation to English.
- **Voice activity detection (VAD)** skips silence, which speeds things up and reduces Whisper's tendency to hallucinate text during quiet passages.
- **No FFmpeg needed.** Decoding goes through PyAV.
- **Light and dark themes**, remembered between sessions along with the rest of your settings.

---

## Requirements

- **Python 3.9+**
- **An NVIDIA GPU** (optional) for acceleration. Without one everything still works on CPU, just slower.
- **A JavaScript runtime** (optional) — only needed for downloading online video. See [below](#javascript-runtime).
- **Telegram API keys** (optional) — only for Telegram mode. See [Transcribing a Telegram group](#transcribing-a-telegram-group).

---

## Installation

```bash
git clone https://github.com/eulerchavesneto/localscribe.git
cd localscribe

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Then run it:

```bash
python localscribe.py
```

The first transcription downloads the selected Whisper model (a few hundred MB to ~3 GB depending on the model). That happens once and is cached afterwards.

---

## JavaScript runtime

**This only matters if you want to transcribe online videos.** Local files need nothing extra.

YouTube requires clients to solve a JavaScript challenge before it hands out media URLs. Without a runtime that yt-dlp accepts, downloads fail with confusing errors like `Requested format is not available` or `HTTP Error 403: Forbidden`.

Install **one** of these:

| Runtime | Minimum version | |
|---|---|---|
| Node.js | **22.0.0** | https://nodejs.org |
| Deno | 2.3.0 | https://deno.com |
| Bun | 1.2.11 | https://bun.sh |

> **Having the runtime installed is not enough — it must meet the minimum version.** An older Node.js (18, for example) is detected by the system but rejected by yt-dlp, which then silently degrades to a JS-less mode where many videos have no downloadable audio. The app checks the actual version on startup and shows a badge in the header, so you'll know immediately whether yours qualifies.

---

## Usage

Pick a mode with the buttons at the top of the window: **Files & URLs**, **Course** or **Telegram**. The footer's **Transcribe** and **Cancel** buttons apply to the mode you are in, and the model and precision you choose are shared by all three.

### Files & URLs

1. **Add sources** — drag files onto the window, click **Add Files**, or paste links with **Add URLs**.
2. **Pick a model.** `large-v3-turbo` is the default and the best speed/accuracy trade-off for most people. Drop to `small` or `base` if you're on CPU or short on VRAM.
3. **Choose an output folder.** Required when processing more than one source, or any URL.
4. **Select your formats** and hit **Transcribe**.

### Course

1. **Get a manifest** (once per course) — see [Transcribing a whole course](#transcribing-a-whole-course). The **Copy manifest script** button puts the script on your clipboard.
2. **Browse…** to the `manifest.json`. Every module is listed with how many of its lessons are already done; use **All**, **None** or **Unfinished only** to choose.
3. Set the language, prompt and hotwords if the defaults don't fit your subject, pick the output folder and hit **Transcribe**.

### Telegram

1. **API keys…** and **Log in…** (once) — see [Transcribing a Telegram group](#transcribing-a-telegram-group).
2. **Browse groups…** opens a searchable list of all your groups and channels (see below), or just type a name, id, `@username` or link — a `web.telegram.org` address works too. Optionally narrow by topic id or dates, then press **Scan group**. It reports videos, audios, hours and disk space without downloading anything.
3. **Choose what you want** in the *What do you want?* card:
   - **Transcription only** — each video is downloaded, transcribed and deleted; you keep just the text.
   - **Videos only** — downloads and keeps the videos. No transcription, so no model is loaded and the GPU is not used; the footer button becomes **Download**.
   - **Videos + transcription** — keeps the videos and writes the text.

   The options below adapt to the choice (for example, the transcription settings disappear when you only download). Then pick the folders and hit **Transcribe** (or **Download**).

The estimate next to the model dropdown shows how much VRAM the current combination needs and warns you before you start something that won't fit.

#### Finding a group in a long list

With hundreds of chats a dropdown is no use, so **Browse groups…** opens a window of its own:

- **Search** as you type. It ignores accents and capitals, folds fancy Unicode lettering (`𝘼𝙥𝙤𝙡𝙡𝙮𝙤𝙣` is found by typing `apollyon`), and several words narrow the result in any order.
- **Filters:** All / Groups / Channels, *Hide saving-restricted* (on by default, since nothing in those can be downloaded) and *Topics only*.
- **Sort** by name or by most videos.
- **Count videos** counts the videos of the groups currently listed (up to 80 at a time, one request each, nothing downloaded), so you can sort by size. Narrow the list first if it is longer than that.
- Pick with a double-click or **Enter**. **Refresh** reloads your chats from Telegram.

The list is cached in `.localscribe_telegram_groups.json` in your home folder, so it opens instantly next time. It contains the names of your private chats: it is outside the repository and never uploaded.

### Choosing a model

| Model | VRAM (float16) | VRAM (int8_float16) | Notes |
|---|---|---|---|
| `tiny` / `base` | ~0.4–0.5 GB | ~0.3 GB | Fast, noticeably less accurate |
| `small` | ~0.7 GB | ~0.45 GB | Good CPU option |
| `medium` | ~2.0 GB | ~1.1 GB | |
| `distil-large-v3` | ~1.6 GB | ~0.95 GB | Near-large quality, lighter |
| **`large-v3-turbo`** | ~2.2 GB | ~1.2 GB | **Recommended default** |
| `large-v2` / `large-v3` | ~3.7 GB | ~2.1 GB | Most accurate, heaviest |

Measured on an RTX 3050 4GB with `beam_size=5`. If a model doesn't fit in VRAM it spills into system memory and gets dramatically slower — the app warns you first.

---

## Transcribing a whole course

Course mode (and the `course_transcribe.py` command-line tool behind it) batch-transcribes an entire online course hosted on **Panda Video** — currently set up for the Desec Academy, `academy.desecsecurity.com` — without watching or exporting anything by hand. It only works for videos you have legitimate access to, using your own login; nothing is bypassed. The output is for personal study.

**1. Build the manifest** (once per course). Log in to the course site in your browser and open any lesson. Open the console (`F12` → Console), paste the contents of [`course_manifest.js`](course_manifest.js) (in the app: **Copy manifest script**) and press Enter. It reads each lesson page with your own session — one at a time, with a pause, about one per second — then downloads a `manifest.json` with module, title and video id for every lesson. Keep the tab open until it finishes; for a 500-lesson course that takes 10 to 20 minutes. You never type your password anywhere but the course's own login page.

**2. Transcribe it** from the app (**Course** mode) or from the command line. Pick modules by the numbers shown by `--list`, or omit `--modules` to do everything:

```bash
python course_transcribe.py manifest.json --list
python course_transcribe.py manifest.json --modules 4 5 --model small
python course_transcribe.py manifest.json --model large-v3-turbo --compute-type float16 --timestamps   # whole course
```

| Option | Default | |
|---|---|---|
| `--modules N [N ...]` | all | Module numbers from `--list` |
| `--model` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, … |
| `--language` | `pt` | Language code passed to Whisper |
| `--compute-type` | `auto` | `float16` is the most accurate on an NVIDIA GPU (`auto` may pick a lighter one); `int8` for CPU |
| `--prompt` | security vocabulary | Terms (Nmap, Metasploit, …) that help Whisper spell technical words correctly |
| `--hotwords` | Scapy, Wireshark, Nmap, … | Terms Whisper should prefer; pulls decoding toward them harder than `--prompt` (empty turns it off) |
| `--timestamps` | off | Prefix every segment with `[hh:mm:ss]` |
| `--out` | `transcricoes` | Output folder |
| `--referer` | Desec Academy | Site of the course; Panda only serves video with that `Referer` |

Output, ready to feed to an AI assistant:

```
transcricoes/
├── 04_introducao-ao-penetration-testing.md     # whole module in one file
└── 04_introducao-ao-penetration-testing/
    ├── 001_o-que-e-pentest.md                  # one file per lesson
    └── 002_...
```

It is resumable: lessons that already have a `.md` are skipped, so you can stop and run it again. A lesson that fails is reported and the batch continues; run it again to retry only those. Each video is downloaded at the lowest quality (the audio is the same), transcribed, then deleted. `manifest.json` and `transcricoes/` are git-ignored because they are course content.

How it behaves on long runs:

- **Download and transcription overlap.** The next lesson downloads while the GPU works on the current one — still one download at a time, with a short pause between lessons, so the course's servers are never hammered.
- **Network errors are retried** with growing waits (DNS failures, timeouts, dropped connections). Access errors such as `403` or `429` are *not* retried: they are reported.
- **DNS fallback.** If your system's DNS fails to resolve the video host, the script asks a public resolver for its address and carries on, without changing any system setting.
- **Real-world pace.** On an RTX 3050 4 GB with `large-v3-turbo` in `float16`, a 520-lesson, ~67-hour course finished in about 8 hours.

> On CPU a full course takes days. Start with a few modules and the `small` model, or use an NVIDIA GPU with `--model large-v3-turbo`.

---

## Transcribing a Telegram group

Telegram mode (and the `telegram_transcribe.py` command-line tool) works on the videos, video notes, voice messages and audio files of a group or channel **you already belong to**, using your own account. You choose the result: **only the transcription**, **only the videos**, or **both**.

**One-time setup**

1. Create an `api_id` and `api_hash` at [my.telegram.org](https://my.telegram.org) → *API development tools*. They identify the app to Telegram; they are not your password.
2. In the app: **API keys…** saves them to a `.env` file next to the app (git-ignored; see `.env.example`). For the command line, create that file yourself.
3. **Log in…** — Telegram sends a code to your own Telegram app; type it into the dialog, plus your two-step password if you have one. Nothing is stored except the session file `telegram.session`, which works like a password: keep it private (it is git-ignored). From the command line: `python telegram_transcribe.py login`.

**Use it**

```bash
python telegram_transcribe.py dialogs                      # find the group
python telegram_transcribe.py scan "Group name"            # counts videos, hours, GB; downloads nothing
python telegram_transcribe.py run telegram_manifest.json --videos-dir D:\Videos\telegram --timestamps   # videos + transcription
python telegram_transcribe.py run telegram_manifest.json --no-keep-videos --timestamps                  # transcription only
python telegram_transcribe.py run telegram_manifest.json --download-only --videos-dir D:\Videos\telegram  # videos only
```

`scan` accepts a title (or part of it), a numeric id, an `@username` or a link, plus `--topic ID`, `--since`/`--until` (`YYYY-MM-DD`), `--min-seconds`, `--include-documents` (media sent as files) and `--limit N` for a trial run. `run` takes the same model options as the course tool, plus:

| Option | Default | |
|---|---|---|
| `--videos-dir` | `videos_telegram` | Where the videos are kept |
| `--no-keep-videos` | off | **Transcription only:** delete each video after transcribing it |
| `--download-only` | off | **Videos only:** download and keep, with no transcription (no model is loaded). Cannot be combined with `--no-keep-videos` |
| `--out` | `transcricoes_telegram` | Where the transcripts go |
| `--prompt`, `--hotwords` | none | Vocabulary of the subject, to spell technical terms correctly |
| `--max-items N` | all | Only the first N pending items (for a trial) |
| `--include-protected` | off | Also download items with *restrict saving content* (see below) |

While a video downloads, the app's status line (and the command line) show the percentage, speed and time left. A run that is killed mid-download leaves `.part` files and `tg_*` temporary folders behind: a run removes the ones idle for over an hour when it starts, and **Clean leftovers** in the app (or `python telegram_transcribe.py clean --videos-dir D:\Videos\telegram`) removes them right away, so use it when nothing is running.

Output, grouped by topic and month:

```
transcricoes_telegram/<group>/<topic>/
├── 2026-03.md                                 # the month in one file
└── 2026-03/
    └── 2026-03-05_1430_42_ana-celik.md        # date, message id, author
videos_telegram/<group>/<topic>/2026-03/2026-03-05_1430_42_ana-celik.mp4
```

Each `.md` starts with the group, topic, date, author, a link to the message and the original caption. Like the course tool, it is resumable, downloads the next video while the GPU transcribes the current one, and never lets one failed item stop the batch. In *videos only* mode an item counts as done when its file is on disk with the right size, so a half-downloaded file is fetched again; and videos kept earlier can be transcribed later without downloading them a second time.

**What it will not do**

- Media in a chat or message with *restrict saving content* (`noforwards`) is **skipped and listed** by default. To include it, turn on **Include saving-restricted content** in the app (it asks for confirmation and is off again at every launch) or pass `--include-protected` to `telegram_transcribe.py run`. Use it only for content that is yours, or that you have the right to keep: Telegram's terms and your local law are your responsibility. It downloads with your own account.
- It only reads chats your account can already see. It never joins, posts or deletes anything.
- Downloads are sequential with a pause between them, to stay gentle with Telegram's limits; if Telegram asks for a wait (`FloodWait`), it waits.
- It checks free disk space before each download and stops that item, not the whole run, if the video does not fit.

---

## Troubleshooting

**The app closed by itself, or something went wrong with no message**
Everything the app would print, plus every unexpected error with its time and traceback, goes to `~/.localscribe_logs/localscribe.log` (`C:\Users\<you>\.localscribe_logs\` on Windows). This works even when it runs with `pythonw.exe`, which has no console. An error inside the interface also shows a dialog with the log's path. A native crash (CUDA, CTranslate2) leaves a `Fatal Python error` stack dump in the log. If the app was killed from outside, for example by Windows running out of memory, there is no dump, but the next start warns that the last run did not exit normally. Each run starts with a `LocalScribe started` line and ends with `exited normally`. A run that is missing that last line is the one that crashed. Lines such as `Windows fatal exception: code 0xe06d7363` followed by a normal exit are C++ exceptions the libraries handled themselves, and can be ignored.

**"Requested format is not available"**
Almost always a missing or outdated JavaScript runtime — check the badge in the header and see [above](#javascript-runtime).

**"unable to download video data: HTTP Error 403: Forbidden"**
This one is *not* a network problem, and retrying doesn't help. Extraction succeeds — yt-dlp obtains the format URLs — but YouTube then refuses to serve the media, because it now demands a [Proof-of-Origin (PO) token](https://github.com/yt-dlp/yt-dlp/wiki/PO-Token-Guide) on Google Video Server requests for its default player clients.

LocalScribe used to work around this by forcing clients exempt from the GVS token requirement (`web_embedded`, `mweb`, `tv`, `web_safari`). Since December 2026 that forced list triggers *"Sign in to confirm you're not a bot"* instead, so `YOUTUBE_PLAYER_CLIENTS` is now empty and yt-dlp picks its own clients. If 403s come back, try putting that list back in `YOUTUBE_PLAYER_CLIENTS`, update yt-dlp, or install a PO token provider such as [bgutil-ytdlp-pot-provider](https://github.com/Brainicism/bgutil-ytdlp-pot-provider).

**"Sign in to confirm you're not a bot"**
Bot detection, usually triggered by many downloads in quick succession. It clears on its own; retrying immediately won't help.

**The header says CPU but I have an NVIDIA card**
Click **Why no GPU?** for the specific reason. The usual fix is installing the CUDA libraries, which do *not* require the CUDA Toolkit:

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

**Transcription is extremely slow on GPU**
The model probably doesn't fit in VRAM and is spilling into system memory. Switch precision to `int8_float16`, or use a smaller model.

**Repeated or hallucinated text**
Keep the voice filter (VAD) enabled — it skips silent stretches, which is where Whisper tends to invent text.

**Technical terms or acronyms come out wrong** (`Scapy` as `SCAP`, `Wireshark` as `R-Shark`)
Whisper spells by ear. In Course and Telegram mode, put the vocabulary of your subject in **Prompt** and the few terms it keeps missing in **Hotwords**. Hotwords work best short and specific; long lists dilute the effect. Numbers spoken aloud, such as IP addresses, are a known weak spot and often need a manual check.

**Course: `getaddrinfo failed` / the video host does not resolve**
Your router's DNS is failing for the video host. The course tool retries with growing waits and falls back to a public DNS for that host on its own; if it still fails, the log says so and a second run retries only the lessons that failed.

**Course: the manifest is empty or lists no videos**
You were probably not logged in, or the page you ran the script on was not a lesson page (the one with the module menu). Log in, open any lesson, and run the script again.

**Telegram: "Sem login" / "Not logged in"**
Run **Log in…** (or `python telegram_transcribe.py login`) once. If the session was revoked in Telegram's *Devices* list, log in again.

**Telegram: the scan finds fewer videos than the group shows**
By default only media Telegram classes as video, video note, voice or audio is listed. Videos sent *as files* need **Include media sent as files** (`--include-documents`), which is slower. Media with saving restricted is counted separately and skipped unless you opt in (see above).

**Telegram: items fail with "pouco espaço em disco" (low disk space)**
The drive chosen for the videos is almost full. Point **Videos** at another drive, or turn off **Keep the downloaded videos** to delete each one after transcribing, then run again: only the failed items are retried.

---

## How it works

```
Sources (files / URLs)
        │
        ├── URLs → yt-dlp ──→ audio track in a temp folder
        │                     (per-task dir, always cleaned up)
        │
        └── Local files ─────┐
                             ▼
                   faster-whisper (CTranslate2)
                   PyAV decode → 16 kHz mono → GPU/CPU inference
                             │
                             ▼
                 .txt / .srt / .vtt / .json

Course mode (manifest.json)            Telegram mode (your account, Telethon)
        │                                      │
        └─ yt-dlp, lowest quality HLS          └─ scan → manifest → download
           (next lesson downloads while                (next video downloads while
            the GPU works on this one)                  the GPU works on this one)
                  └──────────────┬─────────────────────┘
                                 ▼
                   the same faster-whisper engine
                                 ▼
                   Markdown: one file per item + one per module / month
```

The GUI is `localscribe.py`. The two batch modes live in `course_transcribe.py` and `telegram_transcribe.py`, which the GUI imports and which also run on their own, so a long job can run without the window open.

| File | Purpose |
|---|---|
| `localscribe.py` | The desktop app (all three modes) |
| `course_transcribe.py` | Course mode engine and command-line tool |
| `course_manifest.js` | Console script that builds a course's `manifest.json` |
| `telegram_transcribe.py` | Telegram mode engine and command-line tool |
| `.env.example` | Template for the Telegram API keys (`.env` is git-ignored) |

The `openai-whisper` backend is also selectable if installed, mainly for comparing output against the reference implementation. It's slower, uses roughly twice the memory, and does require FFmpeg.

---

## License

Personal project, provided as-is. Whisper models are released by OpenAI under the MIT license.
