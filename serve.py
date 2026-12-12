"""Local server for the linear VN: serves index.html, story files, live
per-turn narration (/narrate-stream, SSE), story building, provider config.

Run:  python serve.py     then open http://127.0.0.1:8000
Stories are plain JSON in stories/ — no registry, no DB. Story length is
per-story (Story.total_turns / len(events)); nothing assumes a fixed count.
The API key stays server-side (env or .env); /config never returns it.
"""

import argparse
import json
import os
import queue
import re
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from generator import GenerationError, clean_narration, generate_story
from llm import OpenAICompatibleLLM, _is_openrouter, load_api_key, normalize_base_url
from models import BranchConfig, SceneTree, StoryRequest, WorldTerm, from_dict, story_from_dict
from parser import extract_json_object
from prompts import fill, narration_prompt

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "index.html"
STORIES_DIR = ROOT / "stories"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "story"


LLM = OpenAICompatibleLLM(
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:5001/v1"),
    api_key=load_api_key(ROOT),
    model=os.environ.get("OPENAI_MODEL", "koboldcpp"),
    temperature=0.75,
)
_LLM_LOCK = threading.Lock()


def _config_dict() -> dict:
    return {"base_url": LLM.base_url, "model": LLM.model,
            "has_key": bool(LLM.api_key), "timeout": LLM.timeout,
            "temperature": LLM.temperature,
            "max_tokens": LLM.max_tokens,
            "reasoning_effort": LLM.reasoning_effort,
            "reasoning_max_tokens": LLM.reasoning_max_tokens,
            "prose_json": bool(getattr(LLM, "prose_json", False))}


def _opt_int(payload: dict, key: str):
    raw = payload.get(key)
    if raw in (None, ""):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer")


def _apply_config(payload: dict) -> dict:
    """api_key: null=keep, ""=clear, any other string=replace."""
    base_url = normalize_base_url(payload.get("base_url") or "")
    model = (payload.get("model") or "").strip()
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    if not model:
        raise ValueError("model is required")
    with _LLM_LOCK:
        was_openrouter = _is_openrouter(LLM.base_url)
        LLM.base_url = base_url
        LLM.model = model
        if payload.get("api_key") is not None:
            LLM.api_key = payload["api_key"]
        elif _is_openrouter(base_url) and not was_openrouter:
            # FIRST switch to OpenRouter with 'keep key' would otherwise send
            # the previous provider's key -> guaranteed 401. Adopt only a
            # provider-matching env/.env key; otherwise clear so the panel
            # honestly shows "no key" instead of a stale foreign key.
            # (Already on OpenRouter + blank field = keep the OR key.)
            LLM.api_key = load_api_key(ROOT, prefer_openrouter=True)
        if "timeout" in payload:
            raw = payload.get("timeout")
            try:
                val = int(raw) if raw not in (None, "") else 0
            except (TypeError, ValueError):
                val = 0
            LLM.timeout = val or None
        if "temperature" in payload and payload.get("temperature") not in (None, ""):
            LLM.temperature = float(payload["temperature"])
        if "max_tokens" in payload:
            LLM.max_tokens = _opt_int(payload, "max_tokens") or None
        if "reasoning_effort" in payload:
            LLM.reasoning_effort = (payload.get("reasoning_effort") or "").strip() or None
        if "reasoning_max_tokens" in payload:
            LLM.reasoning_max_tokens = _opt_int(payload, "reasoning_max_tokens") or None
        if "prose_json" in payload:
            LLM.prose_json = bool(payload.get("prose_json"))
    return _config_dict()


def _provider_label() -> str:
    return f"{LLM.model or '?'} @ {LLM.base_url or '?'}"


def _safe_story_path(name: str) -> Path:
    name = (name or "").strip()
    candidate = STORIES_DIR / name
    if not name or Path(name).name != name or candidate.suffix != ".json":
        raise ValueError("file must be a plain .json filename")
    return candidate


def _save_story(name: str, data) -> dict:
    if not isinstance(data, dict):
        raise ValueError("story data must be a JSON object")
    STORIES_DIR.mkdir(parents=True, exist_ok=True)
    candidate = _safe_story_path(name)
    if candidate.is_file():
        (STORIES_DIR / (candidate.name + ".bak")).write_bytes(candidate.read_bytes())
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    candidate.write_text(text, encoding="utf-8")
    return {"file": candidate.name, "bytes": len(text.encode("utf-8"))}


def _delete_story(name: str) -> dict:
    candidate = _safe_story_path(name)
    if not candidate.is_file():
        raise ValueError("story not found")
    candidate.unlink()
    return {"file": candidate.name, "deleted": True}


def _prepare_build(payload: dict):
    """Validate a build payload: character text is the ONLY required input.

    Everything else — player/character roles, relationship, brief,
    glossary, premise — is AI-generated downstream (resolve step), or
    optionally hinted at via request.brief / legacy request fields."""
    text = (payload.get("character_text") or "").strip()
    if not text:
        raise ValueError("character_text is required — paste the character text")
    raw_req = payload.get("request") or {}
    brief = (raw_req.get("brief") or "").strip()
    request = StoryRequest(
        player_role=(raw_req.get("player_role") or "").strip(),
        character_role=(raw_req.get("character_role") or "").strip(),
        relationship=(raw_req.get("relationship") or "").strip(),
        campaign_request=(raw_req.get("campaign_request") or raw_req.get("premise") or brief or "").strip(),
        glossary_request=(raw_req.get("glossary_request") or "").strip(),
        worldbuilding=[
            WorldTerm(term=w.get("term") or "",
                      definition=w.get("definition") or w.get("desc") or "")
            for w in (raw_req.get("worldbuilding") or [])
            if isinstance(w, dict)
        ] or None,
        premise=(raw_req.get("premise") or "").strip(),
        ending_hint=(raw_req.get("ending_hint") or "").strip(),
    )
    # shorthand/legacy fields fold into the brief as hints (never required)
    if request.premise and request.premise != request.campaign_request:
        request.campaign_request = (request.campaign_request + " " + request.premise).strip() \
            if request.campaign_request else request.premise
    if request.ending_hint and "Ending:" not in request.campaign_request:
        request.campaign_request = (request.campaign_request +
                                    f" Ending: {request.ending_hint}").strip()

    title = (payload.get("title") or "").strip()
    file_name = (payload.get("file") or "").strip() or None
    branch_raw = payload.get("branches") or {}
    def _branch_int(key, default):
        try:
            return int(payload.get(key, branch_raw.get(key, default)))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an integer")
    cfg = BranchConfig(
        acts=_branch_int("acts", 3),
        beats_per_act=_branch_int("beats_per_act", 2),
        events_per_beat=_branch_int("events_per_beat", 2),
        scenes_per_event=_branch_int("scenes_per_event", 1),
    )
    for _name, _val in (("acts", cfg.acts), ("beats_per_act", cfg.beats_per_act),
                        ("events_per_beat", cfg.events_per_beat),
                        ("scenes_per_event", cfg.scenes_per_event)):
        if not (1 <= _val <= 12):
            raise ValueError(f"{_name} must be 1..12, got {_val}")
    return text, request, title, cfg, file_name


def _finish_build(story, file_name) -> dict:
    name = file_name or (_slug(story.name) + ".json")
    result = _save_story(name, asdict(story))
    return {**result, "title": story.name, "turns": len(story.events or []),
            "total_turns": story.total_turns}


def _event_for(story, turn):
    for ev in story.events or []:
        if ev.turn == turn:
            return ev
    raise ValueError(f"story has no turn {turn}")


def _build_narration_prompt(payload: dict) -> tuple[str, str]:
    story = story_from_dict(payload["story"])
    event = _event_for(story, int(payload.get("turn") or payload.get("day") or 1))
    previous_beats = [
        f"Turn {e.turn} — {e.name}: {e.desc or '; '.join(e.story or [])}"
        for e in (story.events or []) if (e.turn or 0) < (event.turn or 0)
    ][-5:]
    prompt = narration_prompt(
        story, event, previous_beats,
        recent_prose=[str(p) for p in (payload.get("recent_prose") or [])],
        direction=str(payload.get("direction") or ""),
    )
    fallback = event.fallback or "\n\n".join(event.story or []) or event.desc or ""
    return prompt, fallback


def _narrate(payload: dict) -> str:
    prompt, fallback = _build_narration_prompt(payload)
    return clean_narration(LLM.complete(prompt), fallback)


def _tree_leaves(tree):
    return [s for a in (tree.acts or []) for b in (a.beats or [])
            for e in (b.events or []) for s in (e.scenes or [])]


def _scene_cue_fallback(scene) -> str:
    return getattr(scene, "scene_details", "") or ""


def _prose_stream_prefix(buf: str) -> str:
    """Decodable prefix of the \"prose\" string in a partial JSON reply.

    Lets the handler forward prose tokens as they arrive even though
    prompt 11 wraps them in JSON. Incomplete trailing escapes stop the
    prefix (they complete on the next chunk)."""
    i = buf.find('"prose"')
    if i < 0:
        return ""
    colon = buf.find(":", i)
    if colon < 0:
        return ""
    q = buf.find('"', colon + 1)
    if q < 0:
        return ""
    escapes = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f",
               '"': '"', "\\": "\\", "/": "/"}
    out: list[str] = []
    j = q + 1
    while j < len(buf):
        c = buf[j]
        if c == '"':
            break
        if c == "\\":
            if j + 1 >= len(buf):
                break
            esc = buf[j + 1]
            if esc == "u":
                if j + 5 >= len(buf):
                    break
                try:
                    out.append(chr(int(buf[j + 2:j + 6], 16)))
                except ValueError:
                    break
                j += 6
                continue
            if esc not in escapes:
                break
            out.append(escapes[esc])
            j += 2
            continue
        out.append(c)
        j += 1
    return "".join(out)


def _build_render_prompt(payload: dict):
    """(prompt, cue-sheet fallback) for one leaf of a scene tree."""
    tree = from_dict(SceneTree, payload["tree"])
    leaves = _tree_leaves(tree)
    idx = int(payload.get("leaf_index") or 0)
    if not (0 <= idx < len(leaves)):
        raise ValueError(f"leaf_index out of range: {idx}")
    scene = leaves[idx]
    cast_by_id = {m.char_id: m for m in (tree.cast or [])}
    active_lines = []
    for cid in (scene.present_characters or []):
        m = cast_by_id.get(cid)
        if m:
            active_lines.append(f"{m.char_id} {m.name}: {m.character_details or m.roster_details}")
    prev_parts = []
    for prev in leaves[max(0, idx - 2):idx]:
        prev_parts.append(prev.scene_details)
    for prose in [str(p) for p in (payload.get("recent_prose") or [])][-2:]:
        prev_parts.append(f"[previously rendered]\n{prose}")
    prompt = fill(
        "11_prose",
        tone=(tree.world.tone_compass if tree.world else "") or "Balanced dramatic storytelling.",
        narrative_phase=scene.phase or "",
        active_character_cards="\n".join(active_lines) or "(no character cards)",
        previous_scenes="\n\n".join(prev_parts) or "(none — first scene)",
        scene_details=scene.scene_details or "",
    )
    direction = str(payload.get("direction") or "").strip()
    if _prose_json_enabled():
        plain_line = "OUTPUT FORMAT — reply with ONLY the plain prose text. No labels, no JSON, no markdown."
        json_line = ('OUTPUT FORMAT — reply with ONLY a JSON object: {"prose": "<the full prose text>"}. '
                     "Put the entire prose inside the prose string, properly escaped. "
                     "No other text before or after the JSON.")
        prompt = prompt.replace(plain_line, json_line) if plain_line in prompt else prompt + "\n" + json_line
    if direction:
        prompt += f"\nReader direction (honour it without breaking the cue sheet): {direction}"
    if _prose_json_enabled():
        prompt += '\nREMINDER: reply with ONLY the JSON object {"prose": "..."} — nothing else.'
    return prompt, _scene_cue_fallback(scene)


def _prose_json_enabled() -> bool:
    return bool(getattr(LLM, "prose_json", False))


def _unwrap_prose_json(reply: str) -> str:
    """Prose text from a JSON-mode reply (complete string); '' if absent."""
    text = _prose_stream_prefix(reply or "")
    return text


def _render_scene(payload: dict) -> str:
    """Stage-3 leaf render: one scene cue sheet -> prose via 11_prose."""
    prompt, fallback = _build_render_prompt(payload)
    reply = LLM.complete(prompt)
    if _prose_json_enabled():
        reply = _unwrap_prose_json(reply) or reply
    return clean_narration(reply, fallback)


def _is_meta_preamble(text: str) -> bool:
    head = (text or "").strip().lower()[:240]
    return head.startswith(("we need to", "i need to", "let me", "okay, we need"))


def _render_attempt_ok(text: str, cue: str):
    """(ok, reason) for one full-story render attempt. A reply only counts
    if it is real prose: non-empty, not the cue-sheet fallback, not a
    meta-planning preamble, and not a fragment."""
    t = (text or "").strip()
    if not t:
        return False, "empty reply (no visible prose)"
    if cue and t == cue.strip():
        return False, "fallback cue sheet only"
    if _is_meta_preamble(t):
        return False, "meta-planning preamble instead of prose"
    if len(t) < 200:
        return False, f"reply too short ({len(t)} chars)"
    return True, ""


def _render_all(payload: dict, emit=None):
    """Render every leaf sequentially with a retry gate: a scene that
    fails keeps being retried in place (up to max_attempts); if it never
    produces real prose the run STOPS there instead of advancing.
    Returns (texts, stopped_at_or_None, last_error). Emits SSE-shaped
    event dicts through emit() when given."""
    def send(obj):
        if emit is not None:
            emit(obj)

    tree = from_dict(SceneTree, payload["tree"])
    leaves = _tree_leaves(tree)
    if not leaves:
        raise ValueError("scene tree has no scenes")
    try:
        max_attempts = max(1, min(5, int(payload.get("max_attempts") or 3)))
    except (TypeError, ValueError):
        max_attempts = 3
    results: list[str] = []
    recent: list[str] = []
    for idx, scene in enumerate(leaves):
        prompt, cue = _build_render_prompt(
            {"tree": payload["tree"], "leaf_index": idx, "recent_prose": recent[-2:],
             "direction": str(payload.get("direction") or "")})
        send({"scene_start": True, "leaf_index": idx, "total": len(leaves),
              "scene_id": scene.scene_id})
        text = ""
        reason = ""
        for attempt in range(1, max_attempts + 1):
            send({"attempt": attempt, "leaf_index": idx})
            buf = ""
            raw = ""
            sent = 0
            json_mode = _prose_json_enabled()
            reasoning_chars = [0]

            def _on_reasoning(t, _idx=idx):
                reasoning_chars[0] += len(t)
                send({"thinking": t, "leaf_index": _idx})

            try:
                with _LLM_LOCK:
                    for chunk in LLM.stream_send(prompt, on_reasoning=_on_reasoning):
                        if json_mode:
                            raw += chunk
                            p = _prose_stream_prefix(raw)
                            if len(p) > sent:
                                send({"text": p[sent:], "leaf_index": idx})
                                sent = len(p)
                                buf = p
                        else:
                            buf += chunk
                            send({"text": chunk, "leaf_index": idx})
            except Exception as e:
                reason = str(e)
                buf = ""
            if not reason or buf.strip():
                ok, why = _render_attempt_ok(buf, cue)
                if not why and reasoning_chars[0] and not buf.strip():
                    why = f"reasoning consumed the entire completion budget ({reasoning_chars[0]} thinking chars)"
                reason = why
                if ok:
                    text = clean_narration(buf, cue).strip()
                    send({"scene_done": True, "leaf_index": idx, "attempt": attempt,
                          "chars": len(text)})
                    break
            send({"attempt_failed": True, "leaf_index": idx, "attempt": attempt,
                  "error": reason})
        if not text:
            return results, idx, reason
        results.append(text)
        recent.append(text)
    return results, None, ""


class Handler(BaseHTTPRequestHandler):
    wbufsize = 0

    def log_message(self, format, *args):
        pass

    def _send(self, code, body: bytes, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _narrate_stream(self, payload):
        try:
            prompt, fallback = _build_narration_prompt(payload)
        except Exception as e:
            self._json(400, {"error": str(e)})
            return
        self._sse_start()

        def push(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        chunks: list[str] = []
        try:
            with _LLM_LOCK:
                for chunk in LLM.stream_send(
                        prompt, on_reasoning=lambda t: push({"thinking": t})):
                    chunks.append(chunk)
                    push({"text": chunk})
            push({"done": True, "text": clean_narration("".join(chunks), fallback)})
        except Exception as e:
            push({"error": str(e), "text": fallback})

    def _render_scene_stream(self, payload):
        """SSE stage-3 render: stream prose tokens as the JSON unwraps."""
        try:
            prompt, fallback = _build_render_prompt(payload)
        except Exception as e:
            self._json(400, {"error": str(e)})
            return
        self._sse_start()

        def push(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        events_q: queue.Queue = queue.Queue()

        def worker():
            buf = ""
            raw = ""
            sent = 0
            json_mode = _prose_json_enabled()
            reasoning_chars = [0]

            def _on_reasoning(t):
                reasoning_chars[0] += len(t)
                events_q.put({"thinking": t})

            try:
                with _LLM_LOCK:
                    for chunk in LLM.stream_send(prompt, on_reasoning=_on_reasoning):
                        if json_mode:
                            raw += chunk
                            p = _prose_stream_prefix(raw)
                            if len(p) > sent:
                                events_q.put({"text": p[sent:]})
                                sent = len(p)
                                buf = p
                        else:
                            buf += chunk
                            events_q.put({"text": chunk})  # plain prose mode
                if not buf.strip():
                    if json_mode and raw.strip():
                        events_q.put({"done": True, "rendered": False,
                                      "error": "model did not return a valid {\"prose\": ...} JSON object",
                                      "text": fallback})
                        return
                    events_q.put({"done": True, "rendered": False,
                                  "error": (f"reasoning consumed the entire completion budget "
                                            f"({reasoning_chars[0]} thinking chars, no visible prose). "
                                            "Raise max_completion_tokens or cap reasoning effort."),
                                  "text": fallback})
                    return
                full = clean_narration(buf, fallback)
                events_q.put({"done": True, "rendered": True, "text": full})
            except Exception as e:
                events_q.put({"done": True, "rendered": False,
                              "error": str(e), "text": fallback})
            finally:
                events_q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = events_q.get()
            if item is None:
                break
            try:
                push(item)
            except (BrokenPipeError, ConnectionResetError):
                break

    def _render_all_stream(self, payload):
        """SSE full-story render test: every scene sequentially, retry-gated."""
        try:
            tree = from_dict(SceneTree, payload["tree"])
            leaves = _tree_leaves(tree)
            if not leaves:
                raise ValueError("scene tree has no scenes")
        except Exception as e:
            self._json(400, {"error": str(e)})
            return
        self._sse_start()

        def push(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        events_q: queue.Queue = queue.Queue()

        def worker():
            try:
                results, stopped, err = _render_all(payload, emit=events_q.put)
                stem = Path(str(payload.get("file") or "story")).stem or "story"
                lines = [f"# {payload['tree'].get('title') or stem} — full render", "",
                         f"Provider: {_provider_label()} | rendered {len(results)}/{len(leaves)} scenes", ""]
                for i, text in enumerate(results):
                    lines += [f"## Scene {i + 1} — {leaves[i].scene_id}", "", text, ""]
                if stopped is not None:
                    lines += [f"## Scene {stopped + 1} — FAILED (run stopped here)",
                              "", f"Last failure: {err}", ""]
                out_file = STORIES_DIR / f"{stem}_fullrender.md"
                STORIES_DIR.mkdir(parents=True, exist_ok=True)
                out_file.write_text("\n".join(lines), encoding="utf-8")
                events_q.put({"done": True, "complete": stopped is None,
                              "stopped_at": stopped, "error": err,
                              "rendered_count": len(results), "total": len(leaves),
                              "file": out_file.name})
            except Exception as e:
                events_q.put({"done": True, "complete": False, "error": str(e)})
            finally:
                events_q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = events_q.get()
            if item is None:
                break
            try:
                push(item)
            except (BrokenPipeError, ConnectionResetError):
                break

    def _build_stream(self, payload):
        try:
            text, request, title, cfg, file_name = _prepare_build(payload)
        except ValueError as e:
            self._json(400, {"error": str(e)})
            return
        self._sse_start()

        def push(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        events_q: queue.Queue = queue.Queue()

        def worker():
            try:
                with _LLM_LOCK:
                    story = generate_story(
                        text, LLM, request=request, title=title, config=cfg,
                        on_step=lambda s: events_q.put({"step": s}),
                        on_chunk=lambda c: events_q.put({"text": c}),
                        on_thinking=lambda t: events_q.put({"thinking": t}))
                events_q.put({"step": "saving story…"})
                events_q.put({"done": True, "result": _finish_build(story, file_name)})
            except GenerationError as e:
                events_q.put({"error": f"{e} | provider: {_provider_label()}"})
            except Exception as e:
                events_q.put({"error": f"{type(e).__name__}: {e} | provider: {_provider_label()}"})
            finally:
                events_q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = events_q.get()
            if item is None:
                break
            try:
                push(item)
            except (BrokenPipeError, ConnectionResetError):
                break

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/config":
            self._json(200, _config_dict())
        elif parsed.path == "/stories.json":
            files = sorted(p.name for p in STORIES_DIR.glob("*.json")) if STORIES_DIR.exists() else []
            self._json(200, {"files": files})
        elif parsed.path == "/story":
            name = (parse_qs(parsed.query).get("file") or [""])[0]
            try:
                candidate = _safe_story_path(name)
                if candidate.is_file():
                    self._send(200, candidate.read_bytes(), "application/json")
                    return
            except ValueError:
                pass
            self._json(404, {"error": "story not found"})
        elif parsed.path in ("/", "/index.html"):
            if INDEX.is_file():
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"index.html not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        allowed = ("/narrate", "/narrate-stream", "/render-scene", "/render-scene-stream", "/render-all-stream", "/config", "/story-save",
                   "/story-delete", "/build-story", "/build-story-stream")
        if self.path not in allowed:
            self._send(404, b"not found", "text/plain")
            return
        payload: dict = {}
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/config":
                self._json(200, _apply_config(payload))
            elif self.path == "/story-save":
                self._json(200, _save_story(payload.get("file") or "", payload.get("data")))
            elif self.path == "/story-delete":
                self._json(200, _delete_story(payload.get("file") or ""))
            elif self.path == "/build-story-stream":
                self._build_stream(payload)
            elif self.path == "/build-story":
                text, request, title, cfg, file_name = _prepare_build(payload)
                try:
                    with _LLM_LOCK:
                        story = generate_story(text, LLM, request=request, title=title,
                                               config=cfg)
                except GenerationError as e:
                    raise ValueError(f"{e} | provider: {_provider_label()}") from e
                self._json(200, _finish_build(story, file_name))
            elif self.path == "/render-scene":
                try:
                    with _LLM_LOCK:
                        rendered = _render_scene(payload)
                    self._json(200, {"text": rendered, "rendered": True})
                except Exception as e:
                    self._json(200, {"text": str(payload.get("fallback") or ""),
                                      "rendered": False, "error": str(e)})
            elif self.path == "/render-scene-stream":
                self._render_scene_stream(payload)
            elif self.path == "/render-all-stream":
                self._render_all_stream(payload)
            elif self.path == "/narrate-stream":
                self._narrate_stream(payload)
            else:
                with _LLM_LOCK:
                    text_out = _narrate(payload)
                self._json(200, {"text": text_out})
        except Exception as e:
            if self.path in ("/config", "/story-save", "/story-delete", "/build-story"):
                self._json(400, {"error": str(e)})
            elif self.path == "/narrate":
                try:
                    _, fallback = _build_narration_prompt(payload)
                except Exception:
                    fallback = str(payload.get("fallback") or "")
                self._json(200, {"text": fallback, "error": str(e)})


def main():
    parser = argparse.ArgumentParser(description="AI Slop VN Gen — linear visual novel server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=None, help="override LLM model id")
    parser.add_argument("--timeout", type=int, default=None,
                        help="per-request LLM timeout in seconds (0 = no timeout)")
    args = parser.parse_args()
    if args.model:
        LLM.model = args.model
    if args.timeout is not None:
        LLM.timeout = args.timeout or None
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving http://{args.host}:{args.port}  (model: {LLM.model or 'unset'} @ {LLM.base_url or '?'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
