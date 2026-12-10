#!/usr/bin/env python3
"""Baixa e/ou transcreve os vídeos e áudios de um grupo do Telegram.

Usa a SUA conta (Telethon/MTProto), só para grupos de que você já participa. Você escolhe:
só a transcrição (o vídeo é apagado), só baixar os vídeos (sem modelo, sem texto) ou os dois.
Cada transcrição vira um .md, com um .md por tópico/mês para os estudos. É retomável: o que
já está pronto é pulado.

Passo a passo:
    1. Crie api_id/api_hash em https://my.telegram.org e coloque no arquivo .env
       (veja .env.example).
    2. python telegram_transcribe.py login        # uma vez; o código chega no seu Telegram
    3. python telegram_transcribe.py dialogs      # acha o grupo
    4. python telegram_transcribe.py scan "Nome do grupo"      # lista e mede, sem baixar
    5. python telegram_transcribe.py run telegram_manifest.json --videos-dir D:\\Videos\\telegram
       (acrescente --no-keep-videos para só transcrever, ou --download-only para só baixar)

Conteúdo com "restringir salvamento" (noforwards) é pulado e listado, a menos que você peça
--include-protected (só para conteúdo seu ou que você tem direito de guardar).
Restos de execuções interrompidas (.part, pastas temporárias): python telegram_transcribe.py clean
"""
import argparse
import asyncio
import ctypes
import gc
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# O import abaixo também registra as DLLs da CUDA, então vem antes do faster-whisper.
import course_transcribe as ct
from faster_whisper import WhisperModel
from telethon import TelegramClient, errors, functions, utils
from telethon.tl import types

BASE_DIR = Path(__file__).resolve().parent
KINDS = ("video", "audio")
PAUSE_BETWEEN_DOWNLOADS = 3  # segundos
CHUNK = 50  # mensagens buscadas de uma vez (as referências de arquivo expiram)
MIN_FREE_GB = 2  # folga além do tamanho do arquivo
# O Telegram limita a velocidade por conexão/requisição: baixar o mesmo arquivo em N faixas
# em paralelo soma as velocidades. 1 desliga (volta ao download simples do Telethon).
DOWNLOAD_STREAMS = max(1, int(os.environ.get("LOCALSCRIBE_STREAMS", "4")))
PART_REQUEST = 512 * 1024  # bytes por requisição (múltiplo de 4096; 1 MB é divisível por ele)
MIN_FREE_RAM_MB = 1500  # abaixo disso, o lote pausa antes de baixar/transcrever o próximo
MAX_MEMORY_WAIT = 600  # segundos de pausa por item; passado isso, segue mesmo assim
SCAN_FILTERS = (
    types.InputMessagesFilterVideo,
    types.InputMessagesFilterRoundVideo,
    types.InputMessagesFilterVoice,
    types.InputMessagesFilterMusic,
)


# --- credenciais e conexão -----------------------------------------------------


class TelegramError(Exception):
    """Problema que o usuário pode resolver (sem credenciais, sem login, grupo não achado...)."""


ENV_FILE = BASE_DIR / ".env"
DEFAULT_SESSION = str(BASE_DIR / "telegram")


def load_env(path=ENV_FILE):
    """Lê KEY=VALUE de um .env simples, sem sobrescrever variáveis já definidas."""
    file = Path(path)
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def save_credentials(api_id, api_hash, path=ENV_FILE):
    """Grava TELEGRAM_API_ID/HASH no .env (que o .gitignore já exclui), mantendo o resto."""
    try:
        int(api_id)
    except ValueError:
        raise TelegramError("O api_id deve ser um número.") from None
    if not api_hash.strip():
        raise TelegramError("Informe o api_hash.")
    new = {"TELEGRAM_API_ID": str(api_id).strip(), "TELEGRAM_API_HASH": api_hash.strip()}
    file = Path(path)
    lines = file.read_text(encoding="utf-8").splitlines() if file.is_file() else []
    lines = [l for l in lines if l.split("=", 1)[0].strip() not in new]
    lines += [f"{k}={v}" for k, v in new.items()]
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ.update(new)


def has_credentials():
    load_env()
    return bool(os.environ.get("TELEGRAM_API_ID") and os.environ.get("TELEGRAM_API_HASH"))


def credentials():
    load_env()
    api_id, api_hash = os.environ.get("TELEGRAM_API_ID"), os.environ.get("TELEGRAM_API_HASH")
    if not api_id or not api_hash:
        raise TelegramError("Faltam TELEGRAM_API_ID e TELEGRAM_API_HASH. Crie o arquivo .env (veja .env.example).")
    try:
        return int(api_id), api_hash
    except ValueError:
        raise TelegramError("TELEGRAM_API_ID deve ser um número.") from None


def make_client(session=DEFAULT_SESSION):
    api_id, api_hash = credentials()
    return TelegramClient(session, api_id, api_hash, flood_sleep_threshold=600)


async def connect(session=DEFAULT_SESSION):
    """Conecta sem pedir nada; falha se ainda não houve login (importante em segundo plano)."""
    client = make_client(session)
    await client.connect()
    if not await client.is_user_authorized():
        await client.disconnect()
        raise TelegramError("Sem login no Telegram. Faça o login primeiro.")
    return client


async def account_label(session=DEFAULT_SESSION):
    """'Nome (@usuário)' da conta logada, ou None se não houver credenciais ou login."""
    if not has_credentials():
        return None
    client = make_client(session)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            return None
        me = await client.get_me()
        return f"{me.first_name or ''} (@{me.username or 'sem usuário'})".strip()
    finally:
        await client.disconnect()


async def login(session=DEFAULT_SESSION, ask=None):
    """Entra na conta. `ask(campo)` devolve o texto digitado; campo: phone, code ou password.

    Sem `ask`, o Telethon pergunta no terminal. O código e a senha são só seus: nada disso
    passa por mim nem fica salvo, exceto a sessão (telegram.session), que equivale a uma senha.
    """
    client = make_client(session)
    if ask is None:
        await client.start()
    else:
        await client.start(phone=lambda: ask("phone"), code_callback=lambda: ask("code"),
                           password=lambda: ask("password"))
    me = await client.get_me()
    await client.disconnect()
    return f"{me.first_name or ''} (@{me.username or 'sem usuário'})".strip()


# --- grupo, tópicos, mensagens -------------------------------------------------


def marked_id(entity):
    return utils.get_peer_id(entity)


def normalize_reference(text):
    """Traduz endereços do Telegram Web e links privados t.me/c/ para id ou @usuário.

    web.telegram.org/a/#-1001234567890  -> -1001234567890
    web.telegram.org/k/#@usuario        -> @usuario
    t.me/c/1234567890/123               -> -1001234567890   (grupo privado, link de mensagem)
    """
    text = text.strip()
    web = re.search(r"web\.telegram\.org/.*#(-?\d+)\s*$", text)
    if web:
        return web.group(1)
    web_user = re.search(r"web\.telegram\.org/.*#@(\w+)", text)
    if web_user:
        return "@" + web_user.group(1)
    private = re.search(r"t\.me/c/(\d+)", text)
    if private:
        return "-100" + private.group(1)
    return text


async def resolve_group(client, text):
    """Aceita link/@usuario, id numérico ou parte do título entre os seus chats."""
    text = normalize_reference(text)
    if text.startswith(("http", "@", "t.me")):
        try:
            return await client.get_entity(text)
        except ValueError:
            raise TelegramError(
                f"Não consegui abrir '{text}'. Use o nome do grupo, o id numérico ou um link "
                "t.me/usuario; e confirme que a sua conta participa dele.") from None
    wanted = text.strip().lower()
    matches = []
    async for dialog in client.iter_dialogs():
        if not (dialog.is_group or dialog.is_channel):
            continue
        ids = {str(dialog.id), str(abs(dialog.id)), str(dialog.entity.id)}
        if text.strip() in ids or wanted in (dialog.title or "").lower():
            matches.append(dialog)
    if not matches:
        raise TelegramError(f"Nenhum grupo encontrado para '{text}'. Veja a lista de grupos.")
    exact = [d for d in matches if (d.title or "").lower() == wanted or str(d.id) == text.strip()]
    if len(matches) > 1 and len(exact) != 1:
        lines = "\n".join(f"  {d.id}  {d.title}" for d in matches[:15])
        raise TelegramError(f"'{text}' bate com mais de um chat; use o id:\n{lines}")
    return (exact or matches)[0].entity


async def entity_from_manifest(client, group):
    try:
        return await client.get_entity(group["id"])
    except ValueError:  # entidade fora do cache da sessão
        await client.get_dialogs()
        return await client.get_entity(group["id"])


async def topic_titles(client, entity):
    """{id do tópico: título} para grupos com tópicos; vazio se não houver ou se falhar."""
    titles = {}
    if not getattr(entity, "forum", False):
        return titles
    try:
        offset_date, offset_id, offset_topic = None, 0, 0
        while True:
            res = await client(functions.messages.GetForumTopicsRequest(
                peer=entity, offset_date=offset_date, offset_id=offset_id,
                offset_topic=offset_topic, limit=100))
            for topic in res.topics:
                titles[topic.id] = topic.title
            if len(res.topics) < 100:
                break
            last = res.topics[-1]
            top = next((m for m in res.messages if m.id == last.top_message), None)
            if top is None:
                break
            offset_date, offset_id, offset_topic = top.date, last.top_message, last.id
    except Exception as exc:  # sem título, o tópico vira "topico-<id>"
        print(f"  (não consegui ler os nomes dos tópicos: {exc})", file=sys.stderr)
    return titles


def topic_of(msg):
    reply = msg.reply_to
    if reply is not None and getattr(reply, "forum_topic", False):
        return reply.reply_to_top_id or reply.reply_to_msg_id
    return None


def classify(msg):
    """'video', 'audio' ou None (GIFs, figurinhas e arquivos que não são mídia ficam de fora)."""
    if msg is None or getattr(msg, "gif", None) or getattr(msg, "sticker", None):
        return None
    if msg.video or msg.video_note:
        return "video"
    if msg.voice or msg.audio:
        return "audio"
    mime = (msg.file.mime_type or "") if msg.file else ""
    if mime.startswith("video/"):
        return "video"
    if mime.startswith("audio/"):
        return "audio"
    return None


def sender_name(msg):
    sender = msg.sender
    if sender is None:
        return getattr(msg, "post_author", None) or ""
    name = getattr(sender, "title", None) or " ".join(
        p for p in (getattr(sender, "first_name", None), getattr(sender, "last_name", None)) if p)
    return name or getattr(sender, "username", None) or str(msg.sender_id or "")


def message_link(entity, msg_id):
    username = getattr(entity, "username", None)
    if username:
        return f"https://t.me/{username}/{msg_id}"
    if isinstance(entity, types.Channel):
        return f"https://t.me/c/{entity.id}/{msg_id}"
    return ""


def is_protected(entity, msg):
    return bool(getattr(entity, "noforwards", False) or getattr(msg, "noforwards", False))


def to_item(entity, msg, kind, titles):
    topic_id = topic_of(msg)
    return {
        "id": msg.id,
        "date": msg.date.astimezone().isoformat(timespec="seconds"),
        "kind": kind,
        "size": msg.file.size or 0,
        "duration": msg.file.duration,
        "ext": msg.file.ext or ".bin",
        "sender": sender_name(msg),
        "caption": (msg.raw_text or "").strip(),
        "topic_id": topic_id,
        "topic": titles.get(topic_id, f"topico-{topic_id}") if topic_id else "",
        "link": message_link(entity, msg.id),
        "protected": is_protected(entity, msg),
    }


# --- caminhos e markdown -------------------------------------------------------


def item_paths(group_slug, item, text_root, video_root):
    when = datetime.fromisoformat(item["date"])
    topic = ct.slug(item["topic"] or "geral", 40)
    period = f"{when:%Y-%m}"
    stem = f"{when:%Y-%m-%d_%H%M}_{item['id']}_{ct.slug(item['sender'] or 'anonimo', 20)}"
    folder = Path(group_slug) / topic / period
    return Path(text_root) / folder / f"{stem}.md", Path(video_root) / folder / f"{stem}{item['ext']}"


def item_title(item):
    first_line = item["caption"].splitlines()[0].strip() if item["caption"] else ""
    if first_line:
        return first_line[:80]
    when = datetime.fromisoformat(item["date"])
    return f"{'Vídeo' if item['kind'] == 'video' else 'Áudio'} de {when:%d/%m/%Y %H:%M}"


def render_markdown(group_title, item, segments, timestamps):
    when = datetime.fromisoformat(item["date"])
    meta = [f"Grupo: {group_title}"]
    if item["topic"]:
        meta.append(f"Tópico: {item['topic']}")
    meta.append(f"Data: {when:%d/%m/%Y %H:%M}")
    if item["sender"]:
        meta.append(f"Autor: {item['sender']}")
    lines = [f"# {item_title(item)}", "*" + " · ".join(meta) + "*"]
    if item["link"]:
        lines.append(f"*Mensagem: {item['link']}*")
    if item["caption"]:
        lines += ["", "> " + item["caption"].replace("\n", "\n> ")]
    lines.append("")
    if timestamps:
        lines += [f"[{ct.hms(start)}] {text}" for start, text in segments]
    else:
        lines.append(" ".join(text for _, text in segments))
    return "\n".join(lines) + "\n"


def write_period_file(period_dir):
    """Junta as transcrições do mês em <tópico>/<AAAA-MM>.md."""
    files = sorted(period_dir.glob("*.md"))
    if files:
        period_dir.with_suffix(".md").write_text(
            "\n\n---\n\n".join(p.read_text(encoding="utf-8") for p in files), encoding="utf-8")


# --- download ------------------------------------------------------------------


def readable_size(num_bytes):
    """3_355_443 -> '3.2 MB'."""
    value = float(num_bytes or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024


def readable_time(seconds):
    """80 -> '1m20s'; 3720 -> '1h02m'; None -> '--'."""
    if seconds is None:
        return "--"
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


# pastas criadas por tempfile.mkdtemp(prefix="tg_"): "tg_" + 8 caracteres
_TEMP_DIR = re.compile(r"tg_[a-z0-9_]{8}$")


def memory_available_mb():
    """RAM disponível (MB) para novos processos, ou None se não der para medir.

    No Windows usa GlobalMemoryStatusEx (sem dependências); no Linux lê /proc/meminfo."""
    try:
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong),
                            ("avail_virtual", ctypes.c_ulonglong),
                            ("avail_extended", ctypes.c_ulonglong)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.avail_phys / 1024**2
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError, AttributeError):
        pass
    return None


async def wait_for_memory(emit, cancel=None):
    """Pausa o lote enquanto houver pouca RAM livre (outros programas abertos, WSL, navegador...).

    Libera o que o próprio Python já soltou (gc) e testa de 5 em 5 s, no máximo MAX_MEMORY_WAIT.
    Com a memória cheia o Windows passa a paginar em disco, o notebook esquenta e o processo
    acaba morto; esperar costuma ser melhor do que travar o lote."""
    available = memory_available_mb()
    if available is None or available >= MIN_FREE_RAM_MB:
        return
    gc.collect()
    waited = 0
    while waited < MAX_MEMORY_WAIT:
        available = memory_available_mb()
        if available is None or available >= MIN_FREE_RAM_MB:
            return
        if cancel is not None and cancel.is_set():
            raise ct.Cancelled()
        emit("memory_wait", available_mb=available, needed_mb=MIN_FREE_RAM_MB, waited=waited)
        await asyncio.sleep(5)
        waited += 5


def clean_leftovers(videos_dir=None, min_age=0):
    """Apaga restos de execuções interrompidas: arquivos .part na pasta de vídeos e as pastas
    temporárias tg_* do sistema. Só mexe no que não foi tocado há `min_age` segundos, para não
    atingir um download em andamento. Devolve (quantos itens, bytes liberados)."""
    now, count, freed = time.time(), 0, 0

    def newest(path):
        stamps = [path.stat().st_mtime]
        if path.is_dir():
            stamps += [p.stat().st_mtime for p in path.rglob("*")]
        return max(stamps)

    def size_of(path):
        files = path.rglob("*") if path.is_dir() else [path]
        return sum(p.stat().st_size for p in files if p.is_file())

    targets = []
    if videos_dir and Path(videos_dir).is_dir():
        targets += [p for p in Path(videos_dir).rglob("*.part") if p.is_file()]
    temp = Path(tempfile.gettempdir())
    targets += [p for p in temp.iterdir() if p.is_dir() and _TEMP_DIR.fullmatch(p.name)]
    for path in targets:
        try:
            if now - newest(path) < min_age:
                continue
            freed_here = size_of(path)
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        except OSError:  # em uso ou sem permissão: fica para a próxima
            continue
        count += 1
        freed += freed_here
    return count, freed


async def _parallel_download(client, msg, part, size, streams, callback):
    """Baixa `msg` para `part` em `streams` faixas contíguas simultâneas e confere o tamanho."""
    chunks = -(-size // PART_REQUEST)
    per = -(-chunks // streams)
    done = [0]
    with open(part, "wb") as handle:
        handle.truncate(size)

    async def worker(handle, index):
        first = index * per
        count = min(per, chunks - first)
        if count <= 0:
            return
        pos = first * PART_REQUEST
        async for data in client.iter_download(msg.media, offset=pos, limit=count,
                                               request_size=PART_REQUEST, file_size=size):
            handle.seek(pos)
            handle.write(data)
            pos += len(data)
            done[0] += len(data)
            if callback:
                callback(done[0], size)

    with open(part, "r+b") as handle:
        tasks = [asyncio.ensure_future(worker(handle, i)) for i in range(streams)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    if done[0] != size:
        raise RuntimeError(f"download incompleto ({done[0]} de {size} bytes)")


async def download_to(client, msg, dest, size, progress=None):
    """Baixa para dest de forma atômica (.part -> final). Pula se já estiver completo.

    `progress(atual, total, bytes_por_segundo, segundos_restantes)` é chamada ~2x por segundo."""
    if dest.exists() and size and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest.parent).free
    if free < size + MIN_FREE_GB * 1024**3:
        raise RuntimeError(f"pouco espaço em disco em {dest.parent} ({free / 1024**3:.1f} GB livres)")
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)

    def callback(current, total):
        now = time.monotonic()
        total = total or size
        if now - clock["last"] < 0.5 and current < total:
            return
        clock["last"] = now
        speed = current / max(now - clock["start"], 1e-6)
        progress(current, total, speed, (total - current) / speed if speed and total else None)

    clock = {"start": 0.0, "last": 0.0}
    for attempt in range(3):
        clock["start"], clock["last"] = time.monotonic(), 0.0  # cada tentativa recomeça a medir
        try:
            if DOWNLOAD_STREAMS > 1 and size and size > 8 * PART_REQUEST:
                await _parallel_download(client, msg, part, size, DOWNLOAD_STREAMS,
                                         callback if progress else None)
            else:
                await client.download_media(msg, file=str(part),
                                            progress_callback=callback if progress else None)
            break
        except errors.FloodWaitError as exc:  # além do limite automático do Telethon
            print(f"  Telegram pediu espera de {exc.seconds}s", file=sys.stderr, flush=True)
            await asyncio.sleep(exc.seconds + 5)
    else:
        raise RuntimeError("Telegram bloqueou o download várias vezes seguidas")
    os.replace(part, dest)


# --- núcleo reutilizável (linha de comando e interface gráfica) -----------------


async def list_groups(client, needle=""):
    """[{id, title, kind, forum, protected}] dos seus grupos e canais; kind é 'group' ou 'channel'."""
    needle = needle.lower()
    groups = []
    async for dialog in client.iter_dialogs():
        if (dialog.is_group or dialog.is_channel) and needle in (dialog.title or "").lower():
            groups.append({"id": dialog.id, "title": dialog.title or "",
                           "kind": "channel" if getattr(dialog.entity, "broadcast", False) else "group",
                           "forum": bool(getattr(dialog.entity, "forum", False)),
                           "protected": bool(getattr(dialog.entity, "noforwards", False))})
    return groups


async def count_media(client, group_ids, emit=None, cancel=None, pause=0.4):
    """{id: {"videos": n, "audios": m}} contando por grupo, um de cada vez e com pausa.

    Uma consulta por tipo e por grupo, sem baixar nada. Grupo ilegível vira None.
    """
    emit = emit or (lambda kind, **data: None)
    counts = {}
    for index, group_id in enumerate(group_ids, 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            entity = await entity_from_manifest(client, {"id": group_id})
            videos = await client.get_messages(entity, limit=0, filter=types.InputMessagesFilterVideo)
            audios = await client.get_messages(entity, limit=0, filter=types.InputMessagesFilterMusic)
            counts[group_id] = {"videos": videos.total, "audios": audios.total}
        except Exception:
            counts[group_id] = None
        emit("count", done=index, total=len(group_ids))
        await asyncio.sleep(pause)
    return counts


def manifest_stats(manifest, include_protected=False):
    """Contagens do manifest: itens, baixáveis, protegidos, horas e GB dos baixáveis.

    Com include_protected, os itens de salvamento restrito contam como baixáveis."""
    items = manifest["items"]
    usable = [i for i in items if include_protected or not i["protected"]]
    return {"items": len(items), "usable": len(usable), "protected": len(items) - len(usable),
            "videos": sum(i["kind"] == "video" for i in items),
            "audios": sum(i["kind"] == "audio" for i in items),
            "hours": sum(i["duration"] or 0 for i in usable) / 3600,
            "gigabytes": sum(i["size"] for i in usable) / 1024**3,
            "hours_all": sum(i["duration"] or 0 for i in items) / 3600,
            "gigabytes_all": sum(i["size"] for i in items) / 1024**3}


async def scan_group(client, group_text, *, topic=None, since=None, until=None, min_seconds=5,
                     kinds=None, include_documents=False, limit=None, out=None, emit=None):
    """Lista os vídeos/áudios do grupo (sem baixar) e devolve o manifest; grava em `out`."""
    emit = emit or (lambda kind, **data: None)
    entity = await resolve_group(client, group_text)
    titles = await topic_titles(client, entity)
    since_dt = datetime.fromisoformat(since).astimezone() if since else None
    until_dt = datetime.fromisoformat(until).astimezone() if until else None
    emit("status", text=f"Lendo o grupo '{entity.title}'…")

    found = {}

    def consider(msg):
        kind = classify(msg)
        if not kind or not msg.file:
            return
        if kinds and kind not in kinds:
            return
        if msg.file.duration is not None and msg.file.duration < min_seconds:
            return
        if until_dt and msg.date.astimezone() > until_dt:
            return
        found[msg.id] = to_item(entity, msg, kind, titles)
        if len(found) % 25 == 0:
            emit("status", text=f"{len(found)} vídeos/áudios encontrados…")

    if topic:
        # Dentro de um tópico o Telethon não aceita filtro de tipo: filtro no cliente.
        async for msg in client.iter_messages(entity, reply_to=topic, reverse=True, offset_date=since_dt):
            consider(msg)
    else:
        filters = list(SCAN_FILTERS) + ([types.InputMessagesFilterDocument] if include_documents else [])
        for flt in filters:
            async for msg in client.iter_messages(entity, filter=flt, reverse=True, offset_date=since_dt):
                consider(msg)

    items = sorted(found.values(), key=lambda i: i["date"])
    if limit:
        items = items[:limit]
    manifest = {"group": {"id": marked_id(entity), "title": entity.title, "slug": ct.slug(entity.title, 40)},
                "scanned_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "items": items}
    if out:
        Path(out).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


async def _cancellable(coro, cancel):
    """Roda a corrotina, mas abandona se `cancel` for acionado (cancela o download em curso)."""
    task = asyncio.ensure_future(coro)
    while not task.done():
        if cancel is not None and cancel.is_set():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            raise ct.Cancelled()
        await asyncio.wait({task}, timeout=0.5)
    return task.result()


async def run_manifest(client, manifest, model, *, out="transcricoes_telegram",
                       videos_dir="videos_telegram", keep_videos=True, transcribe=True,
                       kinds=None, max_items=None, language="pt", prompt=None, hotwords=None,
                       timestamps=False, include_protected=False, cancel=None, emit=None):
    """Baixa o que falta no manifest e, conforme o objetivo, guarda os vídeos e/ou transcreve.

    include_protected: também baixa itens de chats/mensagens com "restringir salvamento".
    Desligado por padrão; só use para conteúdo seu ou que você tem direito de guardar.

    Objetivos: transcribe=True, keep_videos=False  -> só a transcrição (o vídeo é apagado);
               transcribe=True, keep_videos=True   -> vídeos guardados + transcrição;
               transcribe=False                    -> só baixar os vídeos (sem modelo, sem texto).

    `model` é um WhisperModel ou uma função sem argumentos que o cria (só chamada se houver
    o que transcrever). `emit(tipo, **dados)` recebe: plan, download, transcribe, progress, ok,
    error, protected. Devolve {"ok", "skipped", "failed", "protected", "seconds", "cancelled",
    "mode"}; mode é "transcribe", "both" ou "download".
    """
    emit = emit or (lambda kind, **data: None)
    group = manifest["group"]
    text_root, video_root = Path(out), Path(videos_dir)
    if not transcribe:
        keep_videos = True  # sem transcrição, o vídeo é o resultado
    mode = "download" if not transcribe else ("both" if keep_videos else "transcribe")
    summary = {"ok": 0, "skipped": 0, "failed": [], "protected": [], "seconds": 0.0,
               "cancelled": False, "mode": mode}

    def finished(md, video, item):
        if transcribe:
            return md.exists()
        return video.exists() and (not item["size"] or video.stat().st_size == item["size"])

    pending = []
    for item in manifest["items"]:
        if kinds and item["kind"] not in kinds:
            continue
        md, video = item_paths(group["slug"], item, text_root, video_root)
        if finished(md, video, item):
            summary["skipped"] += 1
        elif item["protected"] and not include_protected:
            summary["protected"].append(item["id"])
        else:
            pending.append((item, md, video))
    if max_items:
        pending = pending[:max_items]
    emit("plan", pending=len(pending), skipped=summary["skipped"],
         protected=len(summary["protected"]), mode=mode)
    if not pending:
        return summary
    # Restos de uma execução que caiu no meio (só o que está parado há mais de 1 h).
    removed, freed = clean_leftovers(video_root if keep_videos else None, min_age=3600)
    if removed:
        emit("cleaned", removed=removed, freed=freed)
    if transcribe and callable(model):
        model = model()

    entity = await entity_from_manifest(client, group)
    loop = asyncio.get_running_loop()
    total = len(pending)

    def process(index, item, md, media, temporary):
        label = f"[{item['id']}] {item_title(item)}"
        emit("transcribe", label=label, index=index, total=total)
        try:
            segments, duration = ct.transcribe(model, media, language, prompt, hotwords, cancel,
                                               lambda fraction: emit("progress", fraction=fraction))
            md.parent.mkdir(parents=True, exist_ok=True)
            md.write_text(render_markdown(group["title"], item, segments, timestamps), encoding="utf-8")
            write_period_file(md.parent)
            summary["ok"] += 1
            summary["seconds"] += duration or 0
            emit("ok", label=label, minutes=(duration or 0) / 60)
        except ct.Cancelled:
            summary["cancelled"] = True
        except Exception as exc:  # um vídeo com erro não derruba o lote
            summary["failed"].append((label, str(exc)))
            emit("error", label=label, error=str(exc))
        finally:
            if temporary:
                shutil.rmtree(Path(media).parent, ignore_errors=True)
            gc.collect()  # solta o áudio decodificado e os segmentos antes do próximo item

    # Baixa o próximo enquanto a GPU transcreve o atual; um download por vez, com pausa.
    job, index = None, 0
    try:
        for start in range(0, total, CHUNK):
            chunk = pending[start:start + CHUNK]
            messages = await client.get_messages(entity, ids=[item["id"] for item, _, _ in chunk])
            for (item, md, video), msg in zip(chunk, messages):
                if cancel is not None and cancel.is_set():
                    raise ct.Cancelled()
                index += 1
                label = f"[{item['id']}] {item_title(item)}"
                temporary = False
                try:
                    if msg is None or not msg.file:
                        raise RuntimeError("mensagem apagada ou sem arquivo")
                    if is_protected(entity, msg) and not include_protected:
                        summary["protected"].append(item["id"])
                        emit("protected", label=label)
                        continue
                    if not keep_videos:
                        video = Path(tempfile.mkdtemp(prefix="tg_")) / video.name
                        temporary = True
                    await wait_for_memory(emit, cancel)
                    emit("download", label=label, index=index, total=total)
                    def on_download(current, size, speed, eta, label=label, index=index):
                        emit("download_progress", label=label, index=index, total=total,
                             current=current, size=size, speed=speed, eta=eta)

                    await _cancellable(download_to(client, msg, video, item["size"], on_download),
                                       cancel)
                    if not transcribe:  # só baixar: o vídeo guardado é o resultado
                        summary["ok"] += 1
                        summary["seconds"] += item["duration"] or 0
                        emit("ok", label=label, minutes=(item["duration"] or 0) / 60,
                             transcribed=False)
                        await asyncio.sleep(PAUSE_BETWEEN_DOWNLOADS)
                        continue
                except ct.Cancelled:
                    if temporary:
                        shutil.rmtree(video.parent, ignore_errors=True)
                    raise
                except Exception as exc:
                    summary["failed"].append((label, str(exc)))
                    emit("error", label=label, error=str(exc))
                    if temporary:
                        shutil.rmtree(video.parent, ignore_errors=True)
                    continue
                if job:
                    await job  # espera a transcrição anterior terminar antes de lançar a próxima
                job = loop.run_in_executor(None, process, index, item, md, video, temporary)
                await asyncio.sleep(PAUSE_BETWEEN_DOWNLOADS)
    except ct.Cancelled:
        summary["cancelled"] = True
    finally:
        if job:
            await job
    return summary


# --- linha de comando ----------------------------------------------------------


async def cmd_login(args):
    print("O Telegram vai pedir seu telefone, o código recebido no app e, se houver, a senha de 2 etapas.")
    name = await login(args.session)
    print(f"Login ok: {name}. Sessão salva em {args.session}.session (trate como uma senha).")


async def cmd_dialogs(args):
    client = await connect(args.session)
    for group in await list_groups(client, args.filter or ""):
        flags = ["tópicos" if group["forum"] else "", "SALVAMENTO RESTRITO" if group["protected"] else ""]
        print(f"{group['id']:>16}  {group['title']}  {' '.join(f for f in flags if f)}")
    await client.disconnect()


async def cmd_scan(args):
    client = await connect(args.session)
    manifest = await scan_group(
        client, args.group, topic=args.topic, since=args.since, until=args.until,
        min_seconds=args.min_seconds, kinds=args.kinds, include_documents=args.include_documents,
        limit=args.limit, out=args.out, emit=lambda kind, **d: print(d.get("text", "")))
    await client.disconnect()
    stats = manifest_stats(manifest)
    print(f"Grupo: {manifest['group']['title']}")
    print(f"{stats['items']} itens ({stats['videos']} vídeos, {stats['audios']} áudios) -> {args.out}")
    print(f"Baixáveis: {stats['usable']}  ~{stats['hours']:.1f} h de mídia  ~{stats['gigabytes']:.1f} GB em disco")
    if stats["protected"]:
        print(f"Com salvamento restrito (serão pulados): {stats['protected']}")
    if stats["items"] and not stats["usable"]:
        print(f"ATENÇÃO: nada pode ser baixado. Todos os {stats['items']} itens "
              f"(~{stats['hours_all']:.1f} h, ~{stats['gigabytes_all']:.1f} GB) estão com salvamento restrito "
              "pelo grupo. Peça a um administrador para liberar, ou use outro grupo.")


async def cmd_run(args):
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    def load_model():
        print(f"Carregando modelo {args.model}...", flush=True)
        return WhisperModel(args.model, device="auto", compute_type=args.compute_type)

    def show(kind, **data):
        if kind == "plan":
            print(f"{data['skipped']} já feitos, {data['pending']} pendentes, "
                  f"{data['protected']} com salvamento restrito (pulados)")
        elif kind == "ok" and not data.get("transcribed", True):
            print(f"> {data['label']}\n  baixado ({data['minutes']:.0f} min de vídeo)", flush=True)
        elif kind == "ok":
            print(f"> {data['label']}\n  ok ({data['minutes']:.0f} min de áudio)", flush=True)
        elif kind == "error":
            print(f"> {data['label']}\n  ERRO: {data['error']}", file=sys.stderr, flush=True)
        elif kind == "protected":
            print(f"> {data['label']}\n  PULADO (salvamento restrito)", flush=True)
        elif kind == "memory_wait":
            print(f"  RAM baixa ({data['available_mb']:.0f} MB livres, mínimo "
                  f"{data['needed_mb']} MB): aguardando há {data['waited']}s", flush=True)
        elif kind == "cleaned":
            print(f"Restos de execução anterior apagados: {data['removed']} "
                  f"({readable_size(data['freed'])})", flush=True)
        elif kind == "download_progress":
            pct = int(100 * data["current"] / data["size"]) if data["size"] else 0
            line = (f"  baixando {pct}% de {readable_size(data['size'])} · "
                    f"{readable_size(data['speed'])}/s · faltam {readable_time(data['eta'])}")
            if sys.stdout.isatty():  # uma linha que se atualiza
                print("\r" + line.ljust(78), end="\n" if data["current"] >= data["size"] else "",
                      flush=True)
            elif pct // 25 > quarters.get(data["label"], -1):  # sem terminal: a cada 25%
                quarters[data["label"]] = pct // 25
                print(line, flush=True)

    quarters = {}
    if args.download_only and args.no_keep_videos:
        raise TelegramError("--download-only guarda os vídeos; não combina com --no-keep-videos.")
    client = await connect(args.session)
    summary = await run_manifest(
        client, manifest, load_model, out=args.out, videos_dir=args.videos_dir,
        keep_videos=not args.no_keep_videos, transcribe=not args.download_only,
        kinds=args.kinds, max_items=args.max_items,
        language=None if str(args.language).lower() in ("auto", "") else args.language,
        prompt=args.prompt, hotwords=args.hotwords,
        timestamps=args.timestamps, include_protected=args.include_protected, emit=show)
    await client.disconnect()
    if summary["protected"]:
        print(f"{len(summary['protected'])} itens pulados por salvamento restrito: "
              + ", ".join(str(i) for i in summary["protected"][:20]))


async def cmd_clean(args):
    removed, freed = clean_leftovers(args.videos_dir, min_age=args.min_age)
    print(f"Apagados: {removed} (liberou {readable_size(freed)}).")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=DEFAULT_SESSION, help="arquivo de sessão (padrão: telegram.session)")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("login", help="entra na sua conta (interativo, uma vez)")

    p = sub.add_parser("clean", help="apaga restos de execuções interrompidas (.part e pastas tg_*)")
    p.add_argument("--videos-dir", default="videos_telegram", help="pasta de vídeos onde procurar .part")
    p.add_argument("--min-age", type=int, default=0,
                   help="só o que está parado há pelo menos N segundos (padrão 0; use com nada rodando)")

    p = sub.add_parser("dialogs", help="lista seus grupos e canais")
    p.add_argument("--filter", help="só os que contêm este texto")

    p = sub.add_parser("scan", help="lista os vídeos/áudios de um grupo e gera o manifest (não baixa)")
    p.add_argument("group", help="título (ou parte dele), id, @usuário ou link")
    p.add_argument("--topic", type=int, help="só este tópico (id)")
    p.add_argument("--since", help="a partir de AAAA-MM-DD")
    p.add_argument("--until", help="até AAAA-MM-DD")
    p.add_argument("--min-seconds", type=int, default=5, help="ignora mídia mais curta que isso")
    p.add_argument("--include-documents", action="store_true",
                   help="também vídeos/áudios enviados como arquivo (mais lento)")
    p.add_argument("--kinds", nargs="*", choices=KINDS, help="padrão: vídeo e áudio")
    p.add_argument("--limit", type=int, help="só os N primeiros (para testar)")
    p.add_argument("--out", default="telegram_manifest.json")

    p = sub.add_parser("run", help="baixa, guarda o vídeo e transcreve")
    p.add_argument("manifest")
    p.add_argument("--out", default="transcricoes_telegram")
    p.add_argument("--videos-dir", default="videos_telegram", help="onde guardar os vídeos")
    p.add_argument("--no-keep-videos", action="store_true",
                   help="só a transcrição: apaga cada vídeo depois de transcrever")
    p.add_argument("--download-only", action="store_true",
                   help="só baixar e guardar os vídeos, sem transcrever (não carrega o modelo)")
    p.add_argument("--include-protected", action="store_true",
                   help="também baixa itens com 'restringir salvamento' (só conteúdo seu ou que "
                        "você tem direito de guardar; use por sua conta e risco)")
    p.add_argument("--kinds", nargs="*", choices=KINDS)
    p.add_argument("--max-items", type=int, help="só os N primeiros pendentes (para testar)")
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--language", default="pt")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--prompt", default=None, help="vocabulário do assunto, para acertar termos técnicos")
    p.add_argument("--hotwords", default=None, help="termos que o Whisper deve preferir")
    p.add_argument("--timestamps", action="store_true", help="inclui [hh:mm:ss] em cada trecho")
    return ap


def main():
    args = build_parser().parse_args()
    commands = {"login": cmd_login, "dialogs": cmd_dialogs, "scan": cmd_scan, "run": cmd_run,
                "clean": cmd_clean}
    try:
        asyncio.run(commands[args.command](args))
    except TelegramError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
