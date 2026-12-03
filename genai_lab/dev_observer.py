"""개발·시험용 생성 실시간 관측기(11/30 사용자 요청). 배포 기능이 아님 — 환경변수 GENAI_LAB_OBSERVER=1일 때만 켜진다.

보여 주는 것(이 PC 브라우저에만, 127.0.0.1):
  · 생성 호출마다 전달된 문장(문장 그대로 또는 '문장 임베딩'으로 넘긴 경우 그 사실)·참조 그림·seed·단계 수·크기
  · 단계마다 '모델이 지금 그리려는 그림'(x0 예측 = 이전 잠재 − σ·속도) — CPU에서 따로 풀어 그리므로 생성 속도는 그대로
  · 단계마다 '어디를 건드렸나' 열지도(잠재 토큰 16px 칸마다 x0 예측이 직전 단계보다 바뀐 크기), 가장 많이 바뀐 곳 상자
  · 끝나면 '처음 건드린 순서' 지도(칸마다 전체 변화의 절반에 처음 도달한 단계 — 이르면 빨강, 늦으면 파랑)
쓰는 법:
  앱: style_redraw_worker.load_flux_pipeline이 켜져 있으면 attach, draw_candidates가 note로 이름·문장을 붙인다.
  시험 실행기(코덱스): 파이프라인을 만든 뒤 `from genai_lab import dev_observer; dev_observer.attach(pipe)` 한 줄(환경변수가 꺼져 있으면 아무것도 안 함).
  저장 위치: GENAI_LAB_OBSERVER_DIR(없으면 outputs/_observer/<시각-pid>). 브라우저 자동 열기 끄기: GENAI_LAB_OBSERVER_NO_BROWSER=1.
"""
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

ENV = "GENAI_LAB_OBSERVER"
ROOT = Path(__file__).resolve().parents[1]
_ACTIVE = None


def enabled():
    return os.environ.get(ENV) == "1"


# ---------- 순수 계산(테스트 대상) ----------

def change_map(prev, cur, ids, grid_h, grid_w):
    """두 잠재(토큰 × 채널)의 토큰별 변화 크기 → (grid_h, grid_w) 배열. ids = 토큰 위치(…, 1=행, 2=열)."""
    diff = np.linalg.norm(np.asarray(cur, np.float32) - np.asarray(prev, np.float32), axis=-1)
    out = np.zeros((grid_h, grid_w), np.float32)
    out[ids[:, 1].astype(int), ids[:, 2].astype(int)] = diff
    return out


def top_boxes(heat, cell, k=3, q=0.9):
    """열지도 상위(분위수 q 이상) 칸을 이어 붙인 덩어리 중 큰 k개 → 그림 좌표 상자 [x0, y0, x1, y1, 변화 몫]."""
    from scipy import ndimage
    if heat.max() <= 0:
        return []

    mask = heat >= np.quantile(heat, q)
    lab, n = ndimage.label(mask)
    boxes = []
    total = float(heat.sum())
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        share = float(heat[lab == i].sum()) / total
        boxes.append([int(xs.min() * cell), int(ys.min() * cell), int((xs.max() + 1) * cell), int((ys.max() + 1) * cell), round(share, 3)])

    return sorted(boxes, key=lambda b: -b[4])[:k]


def first_touch(maps):
    """단계별 변화 지도 목록 → 칸마다 누적 변화가 전체의 절반에 처음 닿은 단계(0부터)."""
    stack = np.stack(maps)
    cum = np.cumsum(stack, axis=0)
    total = cum[-1]
    reached = cum >= 0.5 * np.maximum(total, 1e-9)
    return np.argmax(reached, axis=0).astype(np.int32)


def heat_rgba(heat, size):
    """열지도 → 반투명 컬러(빨강이 큼) 그림, size=(가로, 세로)."""
    from PIL import Image
    h = heat / heat.max() if heat.max() > 0 else heat
    rgba = np.zeros(h.shape + (4,), np.uint8)
    rgba[..., 0] = (255 * np.clip(2 * h, 0, 1)).astype(np.uint8)
    rgba[..., 1] = (255 * np.clip(2 * h - 1, 0, 1)).astype(np.uint8)
    rgba[..., 2] = (255 * np.clip(1 - 2 * h, 0, 1) * (h > 0.02)).astype(np.uint8)
    rgba[..., 3] = (220 * np.sqrt(h)).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA").resize(size, Image.Resampling.NEAREST)


def order_rgba(order, steps, size):
    """처음 건드린 순서 → 이른 단계 빨강, 늦은 단계 파랑."""
    from PIL import Image
    f = order / max(1, steps - 1)
    rgba = np.zeros(order.shape + (4,), np.uint8)
    rgba[..., 0] = (255 * (1 - f)).astype(np.uint8)
    rgba[..., 2] = (255 * f).astype(np.uint8)
    rgba[..., 1] = 40
    rgba[..., 3] = 170
    return Image.fromarray(rgba, "RGBA").resize(size, Image.Resampling.NEAREST)


# ---------- 기록·화면 ----------

class Observer:
    def __init__(self, root=None, open_browser=True):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.root = Path(root or os.environ.get("GENAI_LAB_OBSERVER_DIR") or ROOT / "outputs" / "_observer" / f"{stamp}-{os.getpid()}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = dict(started=stamp, runs=[])
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        self.vae = None
        self.url = None
        (self.root / "index.html").write_text(VIEWER, encoding="utf-8")
        self._save()
        threading.Thread(target=self._decoder, daemon=True).start()
        self._serve(open_browser and os.environ.get("GENAI_LAB_OBSERVER_NO_BROWSER") != "1")

    def _serve(self, open_browser):
        from functools import partial
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

        class Quiet(SimpleHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def end_headers(self):
                self.send_header("Cache-Control", "no-store")
                super().end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(self.root)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
        (self.root / "url.txt").write_text(self.url + "\n", encoding="utf-8")
        print("DEV_OBSERVER", self.url, self.root, flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(self.url)

    def _save(self):
        with self.lock:
            tmp = self.root / "state.json.tmp"
            tmp.write_text(json.dumps(self.state, ensure_ascii=False, default=float), encoding="utf-8")
            os.replace(tmp, self.root / "state.json")

    def begin(self, label, prompt, references, meta):
        from PIL import Image
        with self.lock:
            idx = len(self.state["runs"])

        d = self.root / f"run{idx:03d}"
        d.mkdir(exist_ok=True)
        refs = []
        for k, im in enumerate(references or []):
            if isinstance(im, Image.Image):
                t = im.convert("RGB")
                t.thumbnail((256, 256))
                t.save(d / f"ref{k}.jpg", quality=85)
                refs.append(f"run{idx:03d}/ref{k}.jpg")

        run = dict(index=idx, label=label, prompt=prompt, references=refs, meta=meta, steps=[], status="그리는 중",
                   started=time.strftime("%H:%M:%S"), dir=f"run{idx:03d}")
        with self.lock:
            self.state["runs"].append(run)

        self._save()
        return run

    def step(self, run, i, sigma, heat, x0_job, cell, size):
        d = self.root / run["dir"]
        heat_rgba(heat, size).save(d / f"heat{i}.png")
        entry = dict(step=i, sigma=round(float(sigma), 4), heat=f"{run['dir']}/heat{i}.png", preview=None,
                     boxes=top_boxes(heat, cell), change=round(float(heat.mean()), 4))
        with self.lock:
            run["steps"].append(entry)

        self._save()
        if x0_job is not None:
            self.jobs.put((run, entry, x0_job))

    def end(self, run, image, maps, cell, size):
        d = self.root / run["dir"]
        if image is not None:
            image.save(d / "final.jpg", quality=90)
            run["final"] = f"{run['dir']}/final.jpg"
        if maps:
            order_rgba(first_touch(maps), len(maps), size).save(d / "order.png")
            run["order"] = f"{run['dir']}/order.png"

        run["status"] = "끝"
        run["seconds"] = round(time.time() - run.pop("_t0", time.time()), 1)
        self._save()

    def _decoder(self):
        while True:
            run, entry, job = self.jobs.get()
            try:
                img = self._decode(job)
                name = f"{run['dir']}/x0-{entry['step']}.jpg"
                img.save(self.root / name, quality=85)
                with self.lock:
                    entry["preview"] = name

                self._save()
            except Exception as error:      # 관측기는 생성을 방해하지 않음 — 미리보기만 빠짐
                with self.lock:
                    entry["preview_error"] = f"{type(error).__name__}: {error}"

                self._save()

    def _decode(self, job):
        """잠재(토큰) → 그림. 파이프라인과 같은 순서(위치로 펼침 → bn 되돌림 → 패치 풀기 → VAE), CPU float32 VAE를 따로 한 번 읽어 씀."""
        import torch
        from PIL import Image
        packed, ids, lh, lw, unpack, unpatch, vae_src = job
        if self.vae is None:
            cls, path = vae_src
            self.vae = cls.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32).to("cpu").eval()

        with torch.no_grad():
            lat = unpack(packed, ids, lh, lw)
            mean = self.vae.bn.running_mean.view(1, -1, 1, 1)
            std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps)
            lat = unpatch(lat * std + mean)
            img = self.vae.decode(lat, return_dict=False)[0][0]

        arr = ((img.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).numpy().astype(np.uint8)
        return Image.fromarray(arr)


def note(pipe, **info):
    """다음 생성 호출에 붙일 이름·문장(관측기가 붙어 있을 때만 의미 있음)."""
    if getattr(pipe, "_dev_observer", None) is not None:
        pipe._dev_observer_note = info


def attach(pipe, root=None, open_browser=True):
    """파이프라인에 관측기를 붙인다(환경변수가 꺼져 있으면 아무것도 안 함). 같은 프로세스에서는 화면 하나를 같이 씀."""
    global _ACTIVE
    if not enabled() or getattr(pipe, "_dev_observer", None) is not None:
        return pipe
    if _ACTIVE is None:
        _ACTIVE = Observer(root, open_browser)

    obs = _ACTIVE
    base = pipe.__class__
    counter = {"n": 0}

    def observed_call(self, *args, **kwargs):
        import torch
        info = getattr(self, "_dev_observer_note", None) or {}
        self._dev_observer_note = None
        counter["n"] += 1
        prompt = info.get("prompt") or kwargs.get("prompt")
        prompt_note = None if kwargs.get("prompt") is not None else ("문장 임베딩으로 전달(문장이 길어 prompt_embeds 사용)" if kwargs.get("prompt_embeds") is not None else None)
        refs = kwargs.get("image")
        refs = refs if isinstance(refs, list) else ([refs] if refs is not None else [])
        gen = kwargs.get("generator")
        seed = info.get("seed")
        if seed is None and isinstance(gen, torch.Generator):
            seed = gen.initial_seed()

        height, width = kwargs.get("height") or 1024, kwargs.get("width") or 1024
        steps = kwargs.get("num_inference_steps", 50)
        tokens = None
        if isinstance(prompt, str) and getattr(self, "tokenizer", None) is not None:
            try:
                tokens = len(self.tokenizer(prompt)["input_ids"])
            except Exception:
                tokens = None

        meta = dict(seed=seed, steps=steps, size=[width, height], guidance=kwargs.get("guidance_scale"), tokens=tokens,
                    prompt_note=prompt_note, pipeline=base.__name__, references=len(refs), call=counter["n"])
        run = obs.begin(info.get("label") or f"{base.__name__} 호출 {counter['n']}", prompt, refs, meta)
        run["_t0"] = time.time()
        vsf = self.vae_scale_factor
        lh, lw = 2 * (int(height) // (vsf * 2)), 2 * (int(width) // (vsf * 2))
        gh, gw = lh // 2, lw // 2
        cell = vsf * 2
        holder = {}
        original_prepare = self.prepare_latents

        def capture(*a, **k):
            latents, ids = original_prepare(*a, **k)
            holder["init"], holder["ids"] = latents.detach().float().cpu(), ids.detach().cpu()
            return latents, ids

        self.prepare_latents = capture
        user_cb = kwargs.pop("callback_on_step_end", None)
        inputs = list(kwargs.pop("callback_on_step_end_tensor_inputs", None) or ["latents"])
        if "latents" not in inputs:
            inputs.append("latents")

        maps, prev = [], {}

        def cb(p, i, t, ck):
            lat = ck["latents"].detach().float().cpu()
            sig = p.scheduler.sigmas.detach().float().cpu()
            s_i, s_n = float(sig[i]), float(sig[i + 1]) if i + 1 < len(sig) else 0.0
            before = prev.get("lat", holder.get("init"))
            x0 = None
            if before is not None and abs(s_n - s_i) > 1e-8:
                v = (lat - before) / (s_n - s_i)
                x0 = before - s_i * v

            base_for_change = prev.get("x0", holder.get("init"))
            if x0 is not None and base_for_change is not None:
                ids = holder["ids"][0].numpy()
                heat = change_map(base_for_change[0].numpy(), x0[0].numpy(), ids, gh, gw)
                maps.append(heat)
                job = (x0, holder["ids"], gh, gw, base._unpack_latents_with_ids, base._unpatchify_latents,
                       (type(p.vae), getattr(p, "name_or_path", None) or p.config._name_or_path))
                obs.step(run, i, s_i, heat, job, cell, (width, height))
                prev["x0"] = x0

            prev["lat"] = lat
            return user_cb(p, i, t, ck) if user_cb else {}

        try:
            out = base.__call__(
                self, *args, callback_on_step_end=cb, callback_on_step_end_tensor_inputs=inputs, **kwargs
            )
        finally:
            self.prepare_latents = original_prepare

        image = getattr(out, "images", [None])[0] if not isinstance(out, tuple) else None
        obs.end(run, image if hasattr(image, "save") else None, maps, cell, (width, height))
        return out

    pipe.__class__ = type(f"Observed{base.__name__}", (base,), {"__call__": observed_call})
    pipe._dev_observer = obs
    pipe._dev_observer_note = None
    return pipe


VIEWER = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>생성 관측기</title>
<style>
:root{--bg:#f6f5f2;--fg:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e2e0db;--accent:#6b4bd8}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececef;--muted:#9a9aa2;--card:#1e1e22;--line:#2f2f35;--accent:#a28bff}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,"Malgun Gothic",sans-serif}
header{position:sticky;top:0;background:var(--bg);padding:12px 16px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
h1{font-size:16px;margin:0}.muted{color:var(--muted)}main{padding:16px;display:grid;gap:16px}
.run{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.run h2{font-size:15px;margin:0 0 6px}.prompt{white-space:pre-wrap;background:var(--bg);border-radius:8px;padding:8px 10px;margin:8px 0;font-size:13px}
.refs img{height:72px;border-radius:6px;margin-right:6px;border:1px solid var(--line)}
.steps{display:flex;gap:10px;overflow-x:auto;padding-bottom:6px}
.step{flex:0 0 auto;width:260px}.frame{position:relative;width:260px;aspect-ratio:var(--ar,1);background:#888;border-radius:6px;overflow:hidden}
.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:fill}.frame .ov{opacity:var(--op,.6)}
.box{position:absolute;border:2px solid #fff;outline:1px solid #000;pointer-events:none}
.cap{font-size:12px;color:var(--muted)}.badge{display:inline-block;padding:1px 8px;border-radius:99px;background:var(--accent);color:#fff;font-size:12px}
label{font-size:13px}
</style></head><body>
<header><h1>생성 관측기</h1><span class="muted" id="info"></span>
<label>열지도 진하기 <input type="range" min="0" max="100" value="60" id="op"></label>
<label><input type="checkbox" id="boxes" checked> 많이 바뀐 곳 상자</label></header>
<main id="runs"></main>
<script>
const op=document.getElementById('op'),bx=document.getElementById('boxes');
op.oninput=()=>document.documentElement.style.setProperty('--op',op.value/100);bx.onchange=draw;
let last=null;
function esc(s){return String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function frame(base,ov,boxes,w,h){
  let s=`<div class="frame" style="--ar:${w}/${h}">`;
  if(base) s+=`<img src="${base}">`; if(ov) s+=`<img class="ov" src="${ov}">`;
  if(bx.checked&&boxes) for(const b of boxes) s+=`<div class="box" style="left:${b[0]/w*100}%;top:${b[1]/h*100}%;width:${(b[2]-b[0])/w*100}%;height:${(b[3]-b[1])/h*100}%"></div>`;
  return s+'</div>';
}
function draw(){
  if(!last) return; const st=last;
  document.getElementById('info').textContent=`시작 ${st.started} · 호출 ${st.runs.length}개 · 0.7초마다 갱신`;
  document.getElementById('runs').innerHTML=st.runs.slice().reverse().map(r=>{
    const [w,h]=r.meta.size; const m=r.meta;
    const steps=r.steps.map(s=>`<div class="step">${frame(s.preview,s.heat,s.boxes,w,h)}
      <div class="cap">단계 ${s.step+1}/${m.steps} · σ ${s.sigma} · 평균 변화 ${s.change}${s.preview?'':' · 그림 푸는 중'}${s.preview_error?' · 미리보기 실패: '+esc(s.preview_error):''}<br>
      많이 바뀐 곳: ${(s.boxes||[]).map(b=>`(${b[0]},${b[1]})~(${b[2]},${b[3]}) ${Math.round(b[4]*100)}%`).join(' / ')||'-'}</div></div>`).join('');
    const fin=r.final?`<div class="step">${frame(r.final,r.order,null,w,h)}<div class="cap">완성 + 처음 건드린 순서(빨강 이른 단계 → 파랑 늦은 단계)</div></div>`:'';
    return `<section class="run"><h2>${esc(r.label)} <span class="badge">${esc(r.status)}</span></h2>
      <div class="cap">${esc(m.pipeline)} · seed ${esc(m.seed)} · ${m.steps}단계 · ${w}×${h} · guidance ${esc(m.guidance)} · 참조 ${m.references}장${m.tokens?` · 토큰 ${m.tokens}`:''}${r.seconds?` · ${r.seconds}초`:''} · 시작 ${r.started}</div>
      <div class="prompt">${r.prompt?esc(r.prompt):esc(m.prompt_note||'(문장 없음)')}</div>
      <div class="refs">${r.references.map(x=>`<img src="${x}">`).join('')}</div>
      <div class="steps">${steps}${fin}</div></section>`}).join('');
}
async function poll(){try{const r=await fetch('state.json?'+Date.now());last=await r.json();draw()}catch(e){} setTimeout(poll,700)}
poll();
</script></body></html>"""
