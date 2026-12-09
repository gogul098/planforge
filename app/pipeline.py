# generated from pipeline/ by assemble.py - do not edit
# ===================== FLOOR PLAN -> EXACT 3D FOR REVIT =====================
# Reads the plan with your model + OCR, solves wall positions from the WRITTEN dimensions,
# and writes plan.json (for build_in_revit.py), model.ifc (Revit: Open/Link IFC) and model.glb (preview).
IMAGE = ""                    # floor-plan image URL or file path (clean scan/export, dimensions visible)
HF_REPO = "floorplan-multitask-effb3-768"
MAX_SIDE = 1280               # inference size (try 1536 for big/dense sheets)
ROTATE_TTA = True             # also read the plan rotated so angled walls / doors lie flat (slower, x(1+angles))
FLIP_TTA = True               # also read the mirrored plan and average (2x model time; the server turns it off)
PREVIEW_3D = True             # preview.png with two 3D renders (slow on CPU; the server draws only the 2D check)

# --- scale: written dimensions are used automatically. Only if the plan has NO dimensions:
METERS_PER_PIXEL = None
BUILDING_WIDTH_M = None       # distance between outermost wall centre-lines
DOOR_WIDTH_M = 0.9            # last-resort estimate

# --- standards (metres). Wall thickness snaps to the nearest option within 35%.
WALL_THICKNESSES = [0.115, 0.15, 0.2, 0.23, 0.3]
EXTERNAL_WALL_M = None        # e.g. 0.23 to force all external walls
INTERNAL_WALL_M = None        # e.g. 0.115 to force all internal walls
DOOR_WIDTHS = [0.75, 0.8, 0.9, 1.0, 1.2]
WALL_HEIGHT, DOOR_HEIGHT = 3.0, 2.1
WINDOW_SILL, WINDOW_HEAD = 0.9, 2.1
SLAB, STAIR_RISE = 0.15, 0.175
# --- stairs / entrance steps: written values on the plan always win; these fill the gaps
PLINTH_HEIGHT = None          # floor level above ground (m), e.g. 0.45; None = from the plan
STAIR_RISE_EXT = 0.15         # riser assumed for outside steps / stepped areas when nothing is written
STEPPED_AREAS = "down"        # stepped areas (L / U steps, seating): "down" = sunken (floor cut out), "up" = raised
# --- the converter PROJECTS what the model marks; it does not fill in for the model.
# Helpers that guess what the model missed are OFF. To switch one on for a plan, add its name:
#   "drawn_windows"  windows read from the drawing where the model marked none
#   "drawn_steps"    steps read from the drawing where the model marked no stairs
#   "stepped_areas"  irregular stair areas become sunken / raised stepped areas with open ground
#   "fill_floor"     carry broken outer walls on and add floor where the wall outline left gaps
#   "widen_doors"    a door marked too narrow gets a standard width
#   "furniture_filter"  drop furniture in the wrong room or outside the building
#   "join_gaps"      join wall pieces across small gaps the model left (up to 1.5 wall thicknesses)
#   "snap_corners"   stretch wall ends (up to 1.5-2 thicknesses) so corners meet
#   "align_walls"    line near-parallel walls up on one centre-line
#   "standard_sizes" snap wall thickness / door width to WALL_THICKNESSES / DOOR_WIDTHS
#   "merge_windows"  merge neighbouring windows on a wall into one
#   "fix_treads"     an implausible tread count -> risers from the storey height
ASSIST = set()                # e.g. ASSIST = {"drawn_windows", "fill_floor"}
OUT_DIR = "/kaggle/working/plan_revit"

# --- furniture: fixtures from the floor-plan model + your trained furniture detector (if available)
MAKE_FURNITURE = True
FURNITURE_REPO = "floorplan-furniture-obb"   # HF model repo from the furniture notebook ("" to skip)
FURNITURE_CONF = 0.4          # always accepted at/above this
FURNITURE_LOW_CONF = 0.15     # weaker hits accepted only when the room fits (bed in a bedroom, ...)
FURNITURE_ZOOMS = (0.75, 1.0, 1.4)   # detector passes at these zooms of the training scale (server: 1.0 only)

import os, sys, re, json, subprocess
if not os.environ.get("P3D_NO_INSTALL"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.6.0",
                    "timm==1.0.31", "huggingface_hub", "trimesh", "shapely", "mapbox-earcut",
                    "ifcopenshell>=0.8.3", "rapidocr_onnxruntime"], check=False)
import cv2, numpy as np, matplotlib.pyplot as plt
from scipy import ndimage
from skimage.morphology import skeletonize

WALL, WIN, DOOR, STAIRS = 2, 1, 2, 11   # room-head wall id; icon-head ids
LAST_ORIGINAL = None
LAST_ICON_PROB = None

import time as _time
TIMES = {}                    # seconds per stage of the last run (printed at the end of the report)
_LAP = [_time.time()]


def _lap(name=None):
    """Book the time since the previous lap to `name` (None: just restart the clock)."""
    now = _time.time()
    if name:
        TIMES[name] = TIMES.get(name, 0.0) + now - _LAP[0]
    _LAP[0] = now


# ----------------------------------------------------------------------------- 1. model inference
def _softmax(z, axis=0):
    z = z - z.max(axis, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis, keepdims=True)
    return z


def _net_probs(net, dev, img, flip=True):
    """RGB image -> (room probs 12xHxW, icon probs 12xHxW), with horizontal-flip averaging.
    `net` is a PyTorch model (Kaggle) or an ONNX Runtime session (server: no PyTorch needed)."""
    h, w = img.shape[:2]
    pad = cv2.copyMakeBorder(img, 0, (32 - h % 32) % 32, 0, (32 - w % 32) % 32,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x = ((pad.astype(np.float32) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]).astype(np.float32)
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    if dev == "onnx":
        name = net.get_inputs()[0].name
        out = net.run(None, {name: x})[0][0]
        if flip:
            out += net.run(None, {name: np.ascontiguousarray(x[:, :, :, ::-1])})[0][0][:, :, ::-1]
            out /= 2
        out = out[:24, :h, :w]
        return _softmax(out[:12].copy()), _softmax(out[12:24].copy())
    import torch
    xt = torch.from_numpy(x).to(dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        out = (net(xt).float() + net(xt.flip(3)).float().flip(3)) / 2 if flip else net(xt).float()
    out = out[0, :, :h, :w]
    return (torch.softmax(out[:12], 0).cpu().numpy().astype(np.float32),
            torch.softmax(out[12:24], 0).cpu().numpy().astype(np.float32))


def _onnx_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, os.cpu_count() or 1)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = False                      # inputs change size from plan to plan
    # no memory pool: ONNX Runtime would keep ~1.2 GB of activation memory after every plan (an Azure B1 has
    # 1.75 GB in total); without it the memory goes back after each plan, at the same speed
    so.enable_cpu_mem_arena = False
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def use_onnx():
    """ONNX Runtime when PyTorch is not installed (the server image), or when asked (PLANFORGE_BACKEND=onnx)."""
    want = os.environ.get("PLANFORGE_BACKEND", "").lower()
    if want in ("onnx", "torch"):
        return want == "onnx"
    try:
        import torch  # noqa: F401
        return False
    except ImportError:
        return True


# ----------------------------------------------------------------------------- model store
# Where the weights come from:
#  * Kaggle: a local checkpoint, or Hugging Face directly.
#  * Server (AZURE_STORAGE_CONNECTION_STRING set): Azure Blob Storage is the copy the app loads from.
#    On every cold start the app asks Hugging Face which version the release tag points at; if Blob holds an
#    older one, the new files are copied HF -> Blob once, then loaded from Blob. If Hugging Face cannot be
#    reached, the version already in Blob is used. Within a running instance the files stay on local disk.
MODEL_CONTAINER = os.environ.get("PLANFORGE_MODEL_CONTAINER", "models")
MODEL_CACHE = os.environ.get("PLANFORGE_MODEL_CACHE", "/tmp/planforge-models")
_STORE_SEEN = {}                                   # repo -> (version, {file: local path}) for this process
import threading as _threading
_STORE_LOCK = _threading.Lock()                    # startup preload and a first request must not fetch at once


def _hf_token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    return token


def model_files(repo_name, files, revision=None, recheck=False):
    """Return (version, {file: local path}) for the given files of a Hugging Face model repo."""
    with _STORE_LOCK:
        return _model_files(repo_name, files, revision, recheck)


def _model_files(repo_name, files, revision=None, recheck=False):
    if repo_name in _STORE_SEEN and not recheck:
        return _STORE_SEEN[repo_name]
    from huggingface_hub import HfApi, hf_hub_download
    rev = revision or MODEL_REVISION
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    sha, repo, token = None, None, None
    try:                                           # which version is released on Hugging Face?
        token = _hf_token()
        api = HfApi(token=token)
        repo = "{}/{}".format(api.whoami()["name"], repo_name)
        try:
            sha = api.model_info(repo, revision=rev).sha
        except Exception:
            sha = api.model_info(repo, revision="main").sha
    except Exception as e:
        print("Hugging Face not reachable ({}): using the stored model".format(type(e).__name__))
    if not conn:                                   # no Blob configured: plain Hugging Face (Kaggle, local)
        if sha is None:
            raise RuntimeError("model unavailable: Hugging Face unreachable and no Blob store configured")
        out = (sha, {f: hf_hub_download(repo, f, revision=sha, token=token) for f in files})
        _STORE_SEEN[repo_name] = out
        return out
    from azure.storage.blob import BlobServiceClient
    cont = BlobServiceClient.from_connection_string(conn).get_container_client(MODEL_CONTAINER)
    try:
        cont.create_container()
    except Exception:
        pass
    vblob = cont.get_blob_client("{}/VERSION".format(repo_name))
    try:
        stored = vblob.download_blob().readall().decode().strip()
    except Exception:
        stored = None
    if sha and sha != stored:                      # new release: copy it into Blob once
        print("new model release {} for {} (Blob had {}): copying to Blob".format(sha[:8], repo_name, (stored or "none")[:8]))
        for f in files:
            src = hf_hub_download(repo, f, revision=sha, token=token)
            with open(src, "rb") as fh:
                cont.get_blob_client("{}/{}/{}".format(repo_name, sha, f)).upload_blob(fh, overwrite=True)
        vblob.upload_blob(sha.encode(), overwrite=True)
        stored = sha
    if stored is None:
        raise RuntimeError("model unavailable: nothing in Blob and Hugging Face unreachable")
    # the version can already be in Blob without every file this engine needs (e.g. an earlier PyTorch build copied
    # best.pt for this release, the ONNX build now needs model.onnx): copy just the missing files, same revision
    for f in files:
        bc = cont.get_blob_client("{}/{}/{}".format(repo_name, stored, f))
        if bc.exists():
            continue
        if repo is None:
            raise RuntimeError("model file {} of release {} is not in Blob and Hugging Face is unreachable".format(
                f, stored[:8]))
        print("{} of release {} missing in Blob: copying it from Hugging Face".format(f, stored[:8]))
        src = hf_hub_download(repo, f, revision=stored, token=token)
        with open(src, "rb") as fh:
            bc.upload_blob(fh, overwrite=True)
    local = {}
    for f in files:                                # Blob -> local disk (same region: seconds)
        dst = os.path.join(MODEL_CACHE, repo_name, stored, f)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            part = "{}.{}.part".format(dst, os.getpid())
            with open(part, "wb") as fh:
                cont.get_blob_client("{}/{}/{}".format(repo_name, stored, f)).download_blob().readinto(fh)
            os.replace(part, dst)
        local[f] = dst
    out = (stored, local)
    _STORE_SEEN[repo_name] = out
    return out


_MODEL = {"net": None, "dev": None, "rev": None, "checked": 0.0}
ORIGINAL_MAX_SIDE = int(os.environ.get("PLANFORGE_ORIGINAL_MAX_SIDE", "4000"))   # OCR reads at most this size too
LAST_SOURCE_W = None
MODEL_REVISION = os.environ.get("PLANFORGE_MODEL_REV", "prod")   # HF tag/branch that is live; falls back to main
MODEL_CHECK_S = float(os.environ.get("PLANFORGE_MODEL_CHECK_S", "0"))  # 0 = check for a new release only at (cold) start


_LOAD_LOCK = _threading.Lock()


def load_model(force_check=False):
    with _LOAD_LOCK:
        return _load_model(force_check)


def _load_model(force_check=False):
    """The model is loaded once and kept in memory. Every MODEL_CHECK_S seconds (between plans) the
    Hugging Face release tag is checked; only if it moved is the new checkpoint downloaded and swapped in.
    If Hugging Face cannot be reached, the model already loaded keeps working."""
    import time
    now = time.time()
    if _MODEL["net"] is not None and not force_check and (MODEL_CHECK_S <= 0 or now - _MODEL["checked"] < MODEL_CHECK_S):
        return _MODEL["net"], _MODEL["dev"]
    _MODEL["checked"] = now
    if use_onnx():
        try:
            rev, paths = model_files(HF_REPO, ["checkpoints/model.onnx"], recheck=_MODEL["net"] is not None)
        except Exception as e:
            if _MODEL["net"] is not None:
                print("model update check failed ({}); keeping the loaded model".format(e))
                return _MODEL["net"], _MODEL["dev"]
            raise RuntimeError("ONNX model not found ({}). Run the export cell (kaggle/export_onnx.py) once to publish "
                               "checkpoints/model.onnx to Hugging Face.".format(e))
        if _MODEL["net"] is not None and rev == _MODEL["rev"]:
            return _MODEL["net"], _MODEL["dev"]
        sess = _onnx_session(paths["checkpoints/model.onnx"])
        meta = sess.get_modelmeta().custom_metadata_map
        _MODEL.update(net=sess, dev="onnx", rev=rev, info="{}, ONNX Runtime".format(meta.get("info", "")),
                      rotation_trained=meta.get("rotation_trained") == "1")
        print("model loaded (ONNX): revision", rev)
        return sess, "onnx"
    local = "/kaggle/working/checkpoints/best.pt"
    if os.path.exists(local):
        ckpt, rev = local, "local"
    else:
        try:
            rev, paths = model_files(HF_REPO, ["checkpoints/best.pt"], recheck=_MODEL["net"] is not None)
        except Exception as e:
            if _MODEL["net"] is not None:
                print("model update check failed ({}); keeping the loaded model".format(e))
                return _MODEL["net"], _MODEL["dev"]
            raise
        if _MODEL["net"] is not None and rev == _MODEL["rev"]:
            return _MODEL["net"], _MODEL["dev"]
        ckpt = paths["checkpoints/best.pt"]
    import torch, segmentation_models_pytorch as smp
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_out = int(ck.get("n_out") or ck["ema"]["segmentation_head.0.weight"].shape[0])   # 27 (v1) or 32 (v2 heads)
    net = smp.Unet(ck.get("encoder", "tu-efficientnet_b3"), encoder_weights=None, classes=n_out,
                   decoder_attention_type="scse")
    net.load_state_dict(ck["ema"]); net.to(dev).eval()
    info = "epoch {}, val score {:.3f}".format(ck.get("epoch", -1) + 1, ck.get("metrics", {}).get("score", float("nan")))
    _MODEL.update(net=net, dev=dev, rev=rev, info=info, rotation_trained=bool(ck.get("rotation_trained")))
    print("model loaded: revision", rev)
    return net, dev


def predict(image_src):
    import urllib.request
    _lap()
    net, dev = load_model()
    _lap("model load")
    if image_src.startswith("http"):
        req = urllib.request.Request(image_src, headers={"User-Agent": "Mozilla/5.0"})
        img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(req, timeout=60).read(), np.uint8),
                           cv2.IMREAD_UNCHANGED)
    else:
        img = cv2.imread(image_src, cv2.IMREAD_UNCHANGED)
    assert img is not None, "could not read IMAGE"
    global LAST_ORIGINAL, LAST_SOURCE_W
    LAST_SOURCE_W = img.shape[1]              # width of the file as uploaded (DXF scale is per pixel of it)
    if max(img.shape[:2]) > ORIGINAL_MAX_SIDE:  # huge scans / 300 dpi A1 sheets: 70 MP would need 3-5 GB here
        k = ORIGINAL_MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:                   # transparent PNG on white, in 16-bit integers (not float64)
        a = img[:, :, 3:4].astype(np.uint16)
        img = ((img[:, :, :3].astype(np.uint16) * a + 255 * (255 - a)) // 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, int(img.max())))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    LAST_ORIGINAL = img                       # full-resolution copy for OCR (small text needs it), <= 4000 px
    s = MAX_SIDE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    room_p, icon_p = _net_probs(net, dev, img, FLIP_TTA)
    views = 1
    if ROTATE_TTA and not _MODEL.get("rotation_trained"):
        # a model trained with rotated plans reads angled walls in one pass; older models learned from plans
        # drawn square to the page: show it extra copies rotated so each family
        # of angled walls lies flat, rotate its answers back and combine (rooms averaged, objects: most sure view).
        # Angles come from the walls the model found in the first pass, not from the ink: dimension ticks, hatching,
        # stair and furniture lines are diagonal too and would cost a full extra pass each.
        angs = _wall_angles(room_p.argmax(0) == WALL, 8.0)[:3]
        r_sum, r_w = room_p.copy(), np.ones((h, w), np.float32)
        for ang in angs:
            M, Mi, size = _rot_frame((h, w), ang)
            rimg = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
            rp, ip = _net_probs(net, dev, rimg, FLIP_TTA)
            valid = cv2.warpAffine(np.ones(size[::-1], np.float32), Mi, (w, h), flags=cv2.INTER_NEAREST)
            back = lambda pr: np.stack([cv2.warpAffine(c, Mi, (w, h), flags=cv2.INTER_LINEAR) for c in pr])
            rp, ip = back(rp), back(ip)
            r_sum += rp * valid
            r_w += valid
            icon_p[1:] = np.maximum(icon_p[1:], ip[1:] * valid)
            views += 1
        room_p = r_sum / r_w
        if angs:
            print("model: also read at {} so angled walls / doors lie flat".format(
                ", ".join("{:.0f} deg".format(a_) for a_ in angs)))
    icon_p[0] = np.clip(1.0 - icon_p[1:].sum(0), 0, 1) if views > 1 else icon_p[0]
    room = room_p.argmax(0).astype(np.uint8)
    icon = icon_p.argmax(0).astype(np.uint8)
    global LAST_ICON_PROB
    LAST_ICON_PROB = (icon_p / np.maximum(icon_p.sum(0, keepdims=True), 1e-6)).astype(np.float16)
    print(f"model: {_MODEL.get('info', '')}, image {w}x{h}, {dev}, {views} view(s){' x2 (mirrored)' if FLIP_TTA else ''}")
    _lap("floor-plan model")
    return img, room, icon


# ----------------------------------------------------------------------------- 2. vectorise
def _components(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(lab == i, st[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


def _cluster(values, tol):
    """Merge nearly equal coordinates so walls line up (grid snapping)."""
    order = np.argsort(values)
    out, group = np.array(values, float), [order[0]] if len(values) else []
    for a, b in zip(order[:-1], order[1:]):
        if values[b] - values[a] <= tol:
            group.append(b)
        else:
            out[group] = np.mean([values[i] for i in group]); group = [b]
    if group:
        out[group] = np.mean([values[i] for i in group])
    return out


def _straight_runs(c, L, G, T):
    """Split a blob (runs along axis 0) into straight, solid wall runs: (centre, a0, a1, thickness)."""
    across = c.sum(0)
    strong = across >= max(L * 0.5, 4)
    out, j = [], 0
    while j < len(strong):
        if not strong[j]:
            j += 1
            continue
        b0 = j
        while j + 1 < len(strong) and (strong[j + 1] or (j + 2 < len(strong) and strong[j + 2])):
            j += 1
        b1 = j
        j += 1
        bands = [(b0, b1)]
        if (b1 - b0 + 1) > 3 * T:
            # wide blob: keep only the columns that run much longer (a wall touching a solid block)
            a = across[b0:b1 + 1]
            keep = a >= 0.6 * a.max()
            sub, k = [], 0
            while k < len(keep):
                if keep[k]:
                    k0 = k
                    while k + 1 < len(keep) and keep[k + 1]:
                        k += 1
                    if (k - k0 + 1) <= 3 * T:
                        sub.append((b0 + k0, b0 + k))
                k += 1
            bands = sub                                 # nothing narrow enough -> blob, skip
        for b0, b1 in bands:
            out.extend(_band_runs(c, b0, b1, L, G))
    return out


def _band_runs(c, b0, b1, L, G):
    out = []
    band = c[:, b0:b1 + 1]
    rows = band.any(1)
    idx = np.where(rows)[0]
    if len(idx) == 0:
        return out
    # split where the band has a long gap (two collinear walls)
    cuts = np.where(np.diff(idx) > G)[0]
    for r0, r1 in zip(np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]):
        if r1 - r0 + 1 < L:
            continue
        seg = band[r0:r1 + 1]
        if seg.any(1).mean() < 0.6:                # mostly empty -> bridged noise, not a wall
            continue
        widths = seg.sum(1)
        t = float(np.median(widths[widths > 0]))
        cols = seg.sum(0)
        centre = b0 + float((cols * np.arange(len(cols))).sum() / cols.sum())
        out.append((centre, float(r0) - 0.5, float(r1) + 0.5, t))   # pixel centres at integers, like `centre`
    return out


def _frame_walls(full, openings_any, icon, T):
    """Horizontal / vertical walls + their openings in one frame (the image, or the image rotated so a
    family of angled walls runs horizontally)."""
    # straight segments: horizontal / vertical runs longer than ~1.6 T. The run length must stay above the
    # thickness of the walls crossing this direction, otherwise a wall's cross-section would read as a wall.
    # Nothing is bridged: a break the model left in a wall stays a break (only 1-2 px antialiasing gaps close).
    L = max(int(round(1.6 * T)), 5) | 1          # odd sizes: an even kernel shifts every wall by 1 px
    segs = []
    G = 3
    for o, ker, gap in (("h", np.ones((1, L), np.uint8), np.ones((1, G), np.uint8)),
                        ("v", np.ones((L, 1), np.uint8), np.ones((G, 1), np.uint8))):
        # merge double-line walls (window drawn as two thin parallel lines) into one solid band
        P = max(3, int(round(0.8 * T))) | 1
        perp = np.ones((P, 1), np.uint8) if o == "h" else np.ones((1, P), np.uint8)
        m = cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, perp)
        # keep only runs in this direction, then close 1-2 px gaps (no larger bridging: the model decides)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, gap)
        for comp, st in _components(m, L):
            x, y, w, h = st[:4]
            c = comp[y:y + h, x:x + w]
            if o == "h":                         # work in "vertical" orientation: runs go down rows
                c, off_run, off_across = c.T, x, y
            else:
                off_run, off_across = y, x
            for centre, a0, a1, t in _straight_runs(c, L, G, T):
                segs.append({"o": o, "c": off_across + centre, "a0": float(off_run + a0),
                             "a1": float(off_run + a1), "t": t})      # thickness as the model drew it
    for o in "hv":
        idx = [i for i, s in enumerate(segs) if s["o"] == o]
        if idx:
            snapped = (_cluster([segs[i]["c"] for i in idx], 0.75 * T) if "align_walls" in ASSIST
                       else [segs[i]["c"] for i in idx])
            for i, c in zip(idx, snapped):
                segs[i]["c"] = float(c)
    # merge collinear pieces of the same wall
    segs.sort(key=lambda s: (s["o"], round(s["c"], 1), s["a0"]))
    merged_segs = []
    for sg in segs:
        p = merged_segs[-1] if merged_segs else None
        bridged = False
        if p and p["o"] == sg["o"] and abs(p["c"] - sg["c"]) < 0.5 and sg["a0"] - p["a1"] < 30 * T:
            # a gap that contains door/window pixels is part of the same wall
            c0, c1 = int(sg["c"] - sg["t"] / 2 - 2), int(sg["c"] + sg["t"] / 2 + 3)
            g0, g1 = int(p["a1"]), int(sg["a0"]) + 1
            band = openings_any[max(c0, 0):c1, g0:g1] if sg["o"] == "h" else openings_any[g0:g1, max(c0, 0):c1]
            bridged = band.size > 0 and band.any(axis=0 if sg["o"] == "h" else 1).mean() > 0.25
        join_gap = 1.5 * T if "join_gaps" in ASSIST else 2.0      # px: only pieces that touch, unless asked
        if p and p["o"] == sg["o"] and abs(p["c"] - sg["c"]) < 0.5 and (sg["a0"] <= p["a1"] + join_gap or bridged):
            lp, ls = p["a1"] - p["a0"], sg["a1"] - sg["a0"]
            p["t"] = (p["t"] * lp + sg["t"] * ls) / (lp + ls)
            p["a1"] = max(p["a1"], sg["a1"])
        else:
            merged_segs.append(dict(sg))
    segs = merged_segs
    # snap ends onto perpendicular walls (clean corners / T-junctions); two passes so both meet
    for _ in range(2):
        for sg in segs:
            for p in segs:
                reach = sg["t"] / 2 + (1.5 * T if "snap_corners" in ASSIST else 2.0)
                if p["o"] == sg["o"] or not (p["a0"] - reach <= sg["c"] <= p["a1"] + reach):
                    continue
                tol = p["t"] / 2 + (1.5 * T if "snap_corners" in ASSIST else 2.0)
                if abs(sg["a0"] - p["c"]) <= tol and abs(sg["a1"] - p["c"]) <= tol:
                    continue                         # both ends inside the same wall: a block (column), not a joint
                if abs(sg["a0"] - p["c"]) <= tol:
                    sg["a0"] = p["c"] - p["t"] / 2
                    sg["j0"] = (p["c"], p["t"])      # joined: perpendicular centre-line + thickness
                if abs(sg["a1"] - p["c"]) <= tol:
                    sg["a1"] = p["c"] + p["t"] / 2
                    sg["j1"] = (p["c"], p["t"])
    segs = [sg for sg in segs if sg["a1"] - sg["a0"] >= 1.5 * T]

    # openings -> intervals on their host wall
    openings = []
    for kind, cls in (("door", DOOR), ("window", WIN)):
        for comp, st in _components(icon == cls, max(12, 0.3 * T * T)):
            x, y, w, h = [float(v) for v in st[:4]]
            x, y = x - 0.5, y - 0.5                     # pixel edges, same convention as the wall centre-lines
            cx, cy = x + w / 2, y + h / 2
            best, best_ov = None, 0.0
            for i, s in enumerate(segs):
                # blob centre must sit on the wall band; score = overlap along the wall axis
                if s["o"] == "h":
                    near, ov = abs(cy - s["c"]) <= s["t"] / 2 + T, min(x + w, s["a1"]) - max(x, s["a0"])
                else:
                    near, ov = abs(cx - s["c"]) <= s["t"] / 2 + T, min(y + h, s["a1"]) - max(y, s["a0"])
                if near and ov > best_ov:
                    best, best_ov = i, ov
            if best is None:
                continue
            s = segs[best]
            u0, u1 = (x, x + w) if s["o"] == "h" else (y, y + h)
            u0, u1 = max(u0, s["a0"]), min(u1, s["a1"])
            if u1 - u0 >= 0.5 * T:
                openings.append({"kind": kind, "wall": best, "u0": u0, "u1": u1})
    # merge overlapping / nearly touching openings on the same wall (doors win over windows)
    openings.sort(key=lambda o: (o["wall"], o["u0"]))
    merged = []
    for o in openings:
        p = merged[-1] if merged else None
        if p and p["wall"] == o["wall"] and o["u0"] <= p["u1"] + T:
            if o["kind"] == p["kind"] or "door" in (o["kind"], p["kind"]):
                p["u1"] = max(p["u1"], o["u1"])
                p["kind"] = "door" if "door" in (o["kind"], p["kind"]) else p["kind"]
                continue
        merged.append(dict(o))

    return segs, merged


def _wall_angles(full, T):
    """Dominant wall directions (degrees, mod 90) other than the image axes, e.g. 30 / 60 for a hexagonal plan.
    Measured from the direction of the mask's edges after smoothing over about a wall thickness, so ragged mask
    edges (JPEG / phone photos) still give clean peaks; straight-edge (Hough) detection breaks up on them."""
    m = full.astype(np.float32)
    sig = max(1.0, T / 2)
    m = cv2.GaussianBlur(m, (0, 0), sig)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sel = mag > 0.25 * mag.max() if mag.max() > 0 else mag > 0
    if not sel.any():
        return []
    # edge normal -> wall direction (+90); weight by edge strength
    ang_all = (np.degrees(np.arctan2(gy[sel], gx[sel])) + 90.0) % 90.0
    hist = np.bincount(np.round(ang_all).astype(int) % 90, weights=mag[sel], minlength=90)[:90]
    sm = np.array([hist[[(i + k) % 90 for k in (-2, -1, 0, 1, 2)]].sum() for i in range(90)])
    out = []
    total = sm.sum()
    for i in np.argsort(-sm):
        if sm[i] < 0.04 * total:
            break
        if min(i, 90 - i) <= 3 or any(min(abs(i - j), 90 - abs(i - j)) <= 3 for j in out):
            continue                        # the image axes, or next to an angle already taken
        # refine to a weighted mean inside the peak
        ks = [(i + k) % 90 for k in range(-3, 4)]
        w = hist[ks]
        ang = (i + np.dot(w, np.arange(-3, 4)) / max(w.sum(), 1e-9)) % 90
        out.append(float(ang))
    return out


def _rot_frame(shape, ang):
    """Affine that rotates the image by -ang (degrees) into an enlarged canvas, and its inverse."""
    H, W = shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)       # positive ang = counter-clockwise on screen
    c, s_ = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * s_ + W * c) + 2, int(H * c + W * s_) + 2
    M[0, 2] += nW / 2 - W / 2
    M[1, 2] += nH / 2 - H / 2
    Mi = cv2.invertAffineTransform(M)
    return M, Mi, (nW, nH)


def _hv_point(o, c, u):
    return (u, c) if o == "h" else (c, u)


def _join_across(segs, T):
    """Ends of walls that meet at an angle (not both h / v in the same frame): extend / trim each end to the
    intersection of the two centre-lines and remember the other wall's thickness (corner solids close)."""
    def line(sg):
        p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
        L = max(np.linalg.norm(p1 - p0), 1e-9)
        return p0, (p1 - p0) / L, L
    for _ in range(2):
        for sg in segs:
            p0, d, L = line(sg)
            for end, key in ((0, "j0"), (1, "j1")):
                if sg.get(key + "_hv"):
                    continue                                   # already joined to a perpendicular wall in its frame
                pe = np.array(sg["p0"] if end == 0 else sg["p1"])
                best = None
                for q in segs:
                    if q is sg:
                        continue
                    q0, e, M = line(q)
                    cr = d[0] * e[1] - d[1] * e[0]
                    if abs(cr) < np.sin(np.radians(12)):      # parallel-ish: not a corner
                        continue
                    # intersection of the two centre-lines
                    tq = ((pe[0] - q0[0]) * d[1] - (pe[1] - q0[1]) * d[0]) / (e[0] * d[1] - e[1] * d[0])
                    X = q0 + e * tq
                    slack = 2 * T if "snap_corners" in ASSIST else 2.0
                    reach_q = q["t"] / 2 + slack
                    if not (-reach_q <= tq <= M + reach_q):
                        continue
                    dist = np.linalg.norm(X - pe)
                    if dist > q["t"] / (2 * abs(cr)) + slack:
                        continue
                    # do not cut a wall in half: the new end must stay on the same side of the old one
                    u = (X - p0) @ d
                    if (end == 0 and u > 0.6 * L) or (end == 1 and u < 0.4 * L):
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, X, q["t"])
                if best is not None:
                    if end == 0:
                        sg["p0"] = [float(best[1][0]), float(best[1][1])]
                    else:
                        sg["p1"] = [float(best[1][0]), float(best[1][1])]
                    sg[key] = (None, best[2])
    return segs


def _edge_direction(full, p0, p1, t, T):
    """Direction (degrees, mod 180) and coherence (0..1) of the model mask's edges around a wall piece."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    pad = int(np.ceil(t / 2 + T)) + 3
    H, W = full.shape
    x0 = max(0, int(min(p0[0], p1[0])) - pad); x1 = min(W, int(max(p0[0], p1[0])) + pad + 1)
    y0 = max(0, int(min(p0[1], p1[1])) - pad); y1 = min(H, int(max(p0[1], p1[1])) + pad + 1)
    win = cv2.GaussianBlur(full[y0:y1, x0:x1].astype(np.float32), (0, 0), max(1.0, T / 4))
    gx, gy = cv2.Sobel(win, cv2.CV_32F, 1, 0), cv2.Sobel(win, cv2.CV_32F, 0, 1)
    d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    n = np.array([-d[1], d[0]]) * (t / 2 + T / 2)
    m = np.zeros(win.shape, np.uint8)
    o = np.array([x0, y0])
    cv2.fillPoly(m, [np.round(np.array([p0 - n, p1 - n, p1 + n, p0 + n]) - o).astype(np.int32)], 1)
    gx, gy = gx[m > 0], gy[m > 0]
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    if jxx + jyy < 1e-6:
        return None, 0.0
    coh = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy)
    normal = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))
    return (normal + 90) % 180, float(coh)


def _drop_cross_stubs(full, segs, T):
    """A short straight-pass (h / v) piece whose surrounding mask edges run at a clearly different angle is a
    stub across a stair-stepped angled or curved wall band, not a wall: drop it so the tracer follows the band
    as one piece. Real short h / v walls and square columns have h / v edges and stay."""
    for sg in segs:
        if sg.get("drop") or sg["frame"] != 0:
            continue
        p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
        L = np.linalg.norm(p1 - p0)
        if L >= 4 * T:
            continue
        ang, coh = _edge_direction(full, p0, p1, sg["t"], T)
        if ang is None or coh < 0.5:
            continue
        own = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])) % 180
        diff = abs(ang - own) % 180
        diff = min(diff, 180 - diff)
        if diff > 25:
            sg["drop"] = True
    return segs


def _join_trace_ends(segs, traced, T):
    """Close the corners where a traced chain meets another wall. The straight wall already claimed the corner
    pixels, so the chain stops about half a wall short of it, often with a tiny kink where the mask's centre-line
    bends into the junction. Drop that kink (shorter than ~T, at a free chain end) and run the chain's end on
    to the other wall's centre-line, only through the corner the model marked (at most ~T past its old end)."""
    seglen = lambda sg: np.hypot(sg["p1"][0] - sg["p0"][0], sg["p1"][1] - sg["p0"][1])
    chains = {}
    for pc in traced:
        if "_chain" in pc:
            chains.setdefault(pc["_chain"], []).append(pc)
    for ch in chains.values():                    # pieces are in path order; trim tiny kinks at free ends
        while len(ch) > 1 and seglen(ch[0]) < T and "j0" not in ch[0]:
            ch.pop(0)["drop"] = True
            ch[0].pop("j0", None)
        while len(ch) > 1 and seglen(ch[-1]) < T and "j1" not in ch[-1]:
            ch.pop()["drop"] = True
            ch[-1].pop("j1", None)
    traced = [pc for pc in traced if not pc.pop("drop", False)]
    walls = segs + traced
    for pc in traced:
        if "_chain" not in pc:
            continue                              # solid blocks stand on their own
        p0, p1 = np.array(pc["p0"]), np.array(pc["p1"])
        L = max(np.linalg.norm(p1 - p0), 1e-9)
        d = (p1 - p0) / L
        for end, key in ((0, "j0"), (1, "j1")):
            if key in pc:
                continue
            pe = p0 if end == 0 else p1
            out_d = -d if end == 0 else d         # pointing away from the piece
            best = None
            for q in walls:
                if q is pc or q.get("_chain", -1) == pc["_chain"]:
                    continue
                q0, q1 = np.array(q["p0"]), np.array(q["p1"])
                M = max(np.linalg.norm(q1 - q0), 1e-9)
                e = (q1 - q0) / M
                cr = d[0] * e[1] - d[1] * e[0]
                if abs(cr) < np.sin(np.radians(12)):
                    continue
                tq = ((pe[0] - q0[0]) * d[1] - (pe[1] - q0[1]) * d[0]) / (e[0] * d[1] - e[1] * d[0])
                if not (-T <= tq <= M + T):
                    continue
                X = q0 + e * tq
                s = (X - pe) @ out_d               # how far the end moves (outwards > 0)
                if s < -q["t"] / 2 or s > q["t"] / (2 * abs(cr)) + T:
                    continue
                if abs(s) > 0.6 * L and s < 0:     # never eat most of the piece
                    continue
                if best is None or abs(s) < best[0]:
                    best = (abs(s), X, q["t"], q, tq, M)
            if best is not None:
                _, X, qt, q, tq, M = best
                pc["p0" if end == 0 else "p1"] = [float(X[0]), float(X[1])]
                pc[key] = (None, qt)
                # the other wall ends right there too (a free end inside the corner block): end it at the
                # shared corner instead of letting it poke through the joint
                reach = pc["t"] / 2 + T
                for qend, qkey, near in ((0, "j0", tq <= reach), (1, "j1", tq >= M - reach)):
                    if near and qkey not in q and not q.get(qkey + "_hv") and 0 < tq < M:
                        q["p0" if qend == 0 else "p1"] = [float(X[0]), float(X[1])]
                        q[qkey] = (None, pc["t"])
    for pc in traced:
        pc.pop("_chain", None)
    return [pc for pc in traced if seglen(pc) >= 1]


def _drawn_windows(segs, merged, image, T, model_shape):
    """Windows the model did not mark, read from the drawing: a gap between two collinear walls with 2+ thin
    lines running along the wall inside its thickness. The two walls become one wall with a window in it.
    Gaps without such lines (doors, passages) are left alone."""
    if image is None:
        return segs, merged, 0
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    k = g.shape[1] / model_shape[1]                     # drawing px per model px
    Hg, Wg = g.shape
    found = 0
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(segs):
            pa0, pa1 = np.array(a["p0"]), np.array(a["p1"])
            La = np.linalg.norm(pa1 - pa0)
            if La < 1e-6:
                continue
            d = (pa1 - pa0) / La
            n = np.array([-d[1], d[0]])
            for j, b in enumerate(segs):
                if j == i:
                    continue
                pb0, pb1 = np.array(b["p0"]), np.array(b["p1"])
                Lb = np.linalg.norm(pb1 - pb0)
                if Lb < 1e-6:
                    continue
                db = (pb1 - pb0) / Lb
                if abs(d[0] * db[1] - d[1] * db[0]) > 0.035:
                    continue                                   # not parallel
                # b must start (one of its ends) just after a ends, on the same line
                ends_b = sorted([pb0, pb1], key=lambda q: (q - pa0) @ d)
                near, far = ends_b
                gap = (near - pa1) @ d
                if not (1.5 * T <= gap <= 14 * T) or abs((near - pa1) @ n) > 0.6 * T or abs((far - pa0) @ n) > 0.6 * T:
                    continue
                t = max(a["t"], b["t"])
                # perpendicular profiles across the wall thickness, along the gap (drawing resolution)
                hits, samples = 0, 0
                for f in np.linspace(0.15, 0.85, 12):
                    c = (pa1 + d * gap * f) * k
                    prof = []
                    for o in np.linspace(-(t / 2 + 1.5) * k, (t / 2 + 1.5) * k, max(9, int(3 * t * k))):
                        x, y = int(round(c[0] + n[0] * o)), int(round(c[1] + n[1] * o))
                        prof.append(g[y, x] < 140 if 0 <= x < Wg and 0 <= y < Hg else False)
                    runs = int(np.sum(np.diff(np.concatenate([[0], np.array(prof, int), [0]])) == 1))
                    samples += 1
                    hits += 2 <= runs <= 5
                if hits < 0.7 * samples:
                    continue
                # merge b into a, window in the gap
                new_end = far
                a["p1"] = [float(new_end[0]), float(new_end[1])]
                src = "j1" if far is pb1 else "j0"              # b's far end keeps its corner join
                for suffix in ("", "_hv"):
                    if src + suffix in b:
                        a["j1" + suffix] = b[src + suffix]
                    else:
                        a.pop("j1" + suffix, None)
                a["t"] = (a["t"] * La + b["t"] * Lb) / (La + Lb)
                for o in merged:
                    if o["wall"] == j:
                        o["wall"] = i
                merged.append({"kind": "window", "wall": i, "u0": 0.0, "u1": 0.0,
                               "q0": [float(pa1[0]), float(pa1[1])], "q1": [float(near[0]), float(near[1])],
                               "source": "drawing"})
                segs.pop(j)
                for o in merged:
                    if o["wall"] > j:
                        o["wall"] -= 1
                found += 1
                changed = True
                break
            if changed:
                break
    return segs, merged, found


def _skeleton_paths(sk):
    """Skeleton pixels -> list of ordered pixel paths, split at junctions and ends."""
    ys, xs = np.nonzero(sk)
    pix = set(zip(xs.tolist(), ys.tolist()))
    nb = lambda p: [(p[0] + dx, p[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    if (dx or dy) and (p[0] + dx, p[1] + dy) in pix]
    deg = {p: len(nb(p)) for p in pix}
    nodes = {p for p, d in deg.items() if d != 2}
    seen_edges, paths = set(), []

    def walk(a, b):
        path = [a, b]
        prev, cur = a, b
        while cur not in nodes:
            nxt = [q for q in nb(cur) if q != prev and (min(cur, q), max(cur, q)) not in seen_edges]
            if not nxt:
                break
            seen_edges.add((min(cur, nxt[0]), max(cur, nxt[0])))
            prev, cur = cur, nxt[0]
            path.append(cur)
        return path

    for a in nodes:
        for b in nb(a):
            e = (min(a, b), max(a, b))
            if e in seen_edges:
                continue
            seen_edges.add(e)
            paths.append(walk(a, b))
    left = [p for p in pix if p not in nodes and not any((min(p, q), max(p, q)) in seen_edges for q in nb(p))]
    while left:                                               # closed loops (no ends, no junctions)
        a = left[0]
        nodes.add(a)
        for b in nb(a)[:1]:
            seen_edges.add((min(a, b), max(a, b)))
            paths.append(walk(a, b))
        nodes.discard(a)
        done = {q for pth in paths for q in pth}
        left = [p for p in left if p not in done]
    return paths


K3_ = np.ones((3, 3), np.uint8)


def _prune_spurs(sk, T):
    """Remove skeleton side branches shorter than ~T (a free end to a junction): edge noise, not wall."""
    sk = sk.copy()
    for _ in range(3):
        paths = _skeleton_paths(sk)
        if len(paths) <= 1:
            break
        deg = {}
        for pth in paths:
            for q in (pth[0], pth[-1]):
                deg[q] = deg.get(q, 0) + 1
        cut = False
        for pth in paths:
            a, b = pth[0], pth[-1]
            free_a, free_b = deg[a] == 1, deg[b] == 1
            if len(pth) < T and (free_a != free_b):          # one free end, the other at a junction
                for q in pth:
                    if q != (b if free_a else a):
                        sk[q[1], q[0]] = False
                cut = True
        if not cut:
            break
    return sk


def _trace_leftovers(model_wall, segs, T):
    """Model wall pixels that no straight wall explains (curved walls, irregular pieces): follow the mask's
    centre-line with straight pieces (Revit walls are straight) no further than ~T/4 from it, thickness as drawn."""
    claimed = np.zeros(model_wall.shape, np.uint8)
    for sg in segs:
        p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        n = np.array([-d[1], d[0]]) * (sg["t"] / 2 + 1)
        # joined ends reach on by half the other wall's thickness (the corner block the 3D / Revit wall fills)
        p0 = p0 - d * ((sg["j0"][1] / 2 if "j0" in sg else 0) + 1)
        p1 = p1 + d * ((sg["j1"][1] / 2 if "j1" in sg else 0) + 1)
        cv2.fillPoly(claimed, [np.round(np.array([p0 - n, p1 - n, p1 + n, p0 + n])).astype(np.int32)], 1)
    left = model_wall & ~(claimed > 0)
    out, chain_id = [], [0]
    for comp, st in _components(left, max(4, int(0.25 * T * T))):
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
        # centre-line of the band with its ragged edges smoothed (JPEG / photo noise grows side branches that
        # cut the line into pieces too short to trace), then the remaining short side branches pruned
        sm = cv2.GaussianBlur(comp.astype(np.float32), (0, 0), max(1.0, T / 4)) > 0.5
        sk = _prune_spurs(skeletonize(sm & (cv2.dilate(comp.astype(np.uint8), K3_) > 0)), T)
        if comp.sum() < 2 * sk.sum():                        # a 1 px sliver along a wall's edge (rounding)
            continue
        ys_, xs_ = np.nonzero(comp)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.stack([xs_, ys_], 1).astype(np.float32))
        rw, rh = rw + 1, rh + 1                              # pixel centres -> pixel edges
        if comp.sum() >= 0.8 * rw * rh and (sk.sum() < 1.5 * T or max(rw, rh) < 3 * min(rw, rh)):
            # a solid block (column, pier, short thick piece): one wall exactly over it, its real size and angle
            a_ = np.radians(ang if rw >= rh else ang + 90)
            d = np.array([np.cos(a_), np.sin(a_)]) * max(rw, rh) / 2
            out.append({"o": "a", "frame": "trace", "t": float(min(rw, rh)), "p0": [cx - d[0], cy - d[1]],
                        "p1": [cx + d[0], cy + d[1]], "j0_hv": False, "j1_hv": False})
            continue
        if sk.sum() < 1.5 * T:
            continue
        for path in _skeleton_paths(sk):
            chain_id[0] += 1
            if len(path) < 1.5 * T:
                continue
            pts = np.array(path, np.float32).reshape(-1, 1, 2)
            poly = cv2.approxPolyDP(pts, max(1.0, T / 4), False).reshape(-1, 2).astype(float)
            idx = [int(np.argmin(np.abs(np.array(path) - q).sum(1))) for q in poly]
            pieces = []
            for k in range(len(poly) - 1):
                seg_px = np.array(path[idx[k]:idx[k + 1] + 1])
                t = 2 * float(np.median(dist[seg_px[:, 1], seg_px[:, 0]])) if len(seg_px) else T
                pieces.append({"o": "a", "frame": "trace", "t": max(t, 1.0), "_chain": chain_id[0],
                               "p0": [float(poly[k][0]), float(poly[k][1])],
                               "p1": [float(poly[k + 1][0]), float(poly[k + 1][1])],
                               "j0_hv": False, "j1_hv": False})
            for k, pc in enumerate(pieces):                   # neighbours share their bend point: close the joint
                if k > 0:
                    pc["j0"] = (None, pieces[k - 1]["t"])
                if k < len(pieces) - 1:
                    pc["j1"] = (None, pieces[k + 1]["t"])
            out.extend(pc for pc in pieces if np.hypot(pc["p1"][0] - pc["p0"][0], pc["p1"][1] - pc["p0"][1]) >= 1)
    return out


def vectorise(room, icon, image=None):
    wall = room == WALL
    openings_any = np.isin(icon, [WIN, DOOR])
    # typical wall thickness T (px) from the medial axis. Measured on a lightly smoothed copy: ragged edges
    # (JPEG / phone plans, stair-stepped angled walls) give the raw skeleton many spurs near the edges, which
    # dragged T down to ~1/3 and broke every threshold that scales with it. Only T uses the smoothed copy.
    smooth = cv2.medianBlur(wall.astype(np.uint8) * 255, 5) > 127
    if smooth.sum() < 0.5 * wall.sum():                         # very thin walls: the filter would erase them
        smooth = wall
    dist = cv2.distanceTransform(smooth.astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(smooth)
    T = float(np.clip(2 * np.median(dist[sk]) if sk.any() else 6, 3, 60))
    model_wall = wall.copy()
    # the model's wall mask is trusted: only 1-2 px specks are removed (no thickness filtering,
    # so thin partitions and walls detached from the main structure are kept)
    # (no morphological opening: it erases thin double-line window walls the model got right;
    #  specks are removed by size below)
    comps = _components(wall, max(4, int(0.25 * T * T)))     # only specks well under a wall's size
    if not comps:
        raise RuntimeError("No walls detected.")
    wall = np.any([m for m, s in comps], axis=0)
    # add whole door/window blobs that touch a wall (they fill the gaps in the wall lines)
    near = cv2.dilate(wall.astype(np.uint8), np.ones((int(2 * T),) * 2)) > 0
    lab, n = ndimage.label(openings_any)
    keep = np.unique(lab[near & (lab > 0)])
    full = wall | np.isin(lab, keep[keep > 0])
    full = cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0

    segs, merged = _frame_walls(full, openings_any, icon, T)
    for sg in segs:                                            # every wall also as two end points (image px)
        sg["frame"] = 0
        e0 = sg["j0"][0] if "j0" in sg else sg["a0"]
        e1 = sg["j1"][0] if "j1" in sg else sg["a1"]
        sg["p0"], sg["p1"] = list(_hv_point(sg["o"], sg["c"], e0)), list(_hv_point(sg["o"], sg["c"], e1))
        sg["j0_hv"], sg["j1_hv"] = "j0" in sg, "j1" in sg
    for o in merged:
        sg = segs[o["wall"]]
        o["q0"], o["q1"] = list(_hv_point(sg["o"], sg["c"], o["u0"])), list(_hv_point(sg["o"], sg["c"], o["u1"]))
    # angled walls (30 / 45 / 60 degree wings ...): rotate the image so they run straight, extract, rotate back
    claimed = np.zeros(full.shape, np.uint8)
    for sg in segs:
        cv2.line(claimed, tuple(int(round(v_)) for v_ in sg["p0"]), tuple(int(round(v_)) for v_ in sg["p1"]),
                 1, max(1, int(round(sg["t"] + T))))
    done_angles = []
    # angles from the WHOLE wall mask: the straight pass above already covers a 30 / 60 degree wall with
    # horizontal / vertical stubs (a 30 degree wall is 2x its thickness wide), so "what is still unexplained"
    # hides exactly the walls we are looking for. The duplicate check below keeps the clean angled wall.
    for ang in _wall_angles(full, T)[:6]:
        if any(min(abs(ang - b_), 90 - abs(ang - b_)) <= 2 for b_ in done_angles):
            continue
        done_angles.append(ang)
        M, Mi, size = _rot_frame(full.shape, ang)
        rest = full.astype(np.uint8)          # whole mask: frame 0 may have chopped this wall into stubs
        rf = cv2.warpAffine(rest, M, size, flags=cv2.INTER_NEAREST) > 0
        ro = cv2.warpAffine(openings_any.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST) > 0
        ri = cv2.warpAffine(icon.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST)
        fsegs, fops = _frame_walls(rf, ro, ri, T)
        back = lambda pt: [float(Mi[0, 0] * pt[0] + Mi[0, 1] * pt[1] + Mi[0, 2]),
                           float(Mi[1, 0] * pt[0] + Mi[1, 1] * pt[1] + Mi[1, 2])]
        base = len(segs)
        for o in fops:                                         # openings: frame coordinates -> image px
            fs = fsegs[o["wall"]]
            merged.append(dict(o, wall=base + o["wall"], q0=back(_hv_point(fs["o"], fs["c"], o["u0"])),
                               q1=back(_hv_point(fs["o"], fs["c"], o["u1"]))))
        for sg in fsegs:
            e0 = sg["j0"][0] if "j0" in sg else sg["a0"]
            e1 = sg["j1"][0] if "j1" in sg else sg["a1"]
            sg.update({"frame": ang, "p0": back(_hv_point(sg["o"], sg["c"], e0)),
                       "p1": back(_hv_point(sg["o"], sg["c"], e1)), "o": "a",
                       "j0_hv": "j0" in sg, "j1_hv": "j1" in sg})
            segs.append(sg)
            cv2.line(claimed, tuple(int(round(v_)) for v_ in sg["p0"]), tuple(int(round(v_)) for v_ in sg["p1"]),
                     1, max(1, int(round(sg["t"] + T))))
    # walls at their OWN angle: a photographed or hand-drawn plan has each wing at a slightly different angle
    # (26-33 and 59-64 degrees on one real plan), so one pass per main angle reads a 32 degree wall in the
    # 29 degree frame as a staircase. Every long straight wall line in the mask that no piece above follows is
    # read again in a small window turned to exactly its angle.
    n_local = 0
    sk_s = skeletonize(cv2.medianBlur(full.astype(np.uint8) * 255, 5) > 127).astype(np.uint8) * 255
    hl = cv2.HoughLinesP(sk_s, 1, np.pi / 720, threshold=max(20, int(3 * T)), minLineLength=max(int(5 * T), 30),
                         maxLineGap=max(int(1.2 * T), 4))
    groups = []
    for x0_, y0_, x1_, y1_ in (hl.reshape(-1, 4) if hl is not None else []):
        q0, q1 = np.array([x0_, y0_], float), np.array([x1_, y1_], float)
        ln = np.linalg.norm(q1 - q0)
        ang_ = float(np.degrees(np.arctan2(q1[1] - q0[1], q1[0] - q0[0])) % 180)
        tilt = ang_ % 90
        if min(tilt, 90 - tilt) < 0.75:                    # straight walls: the axis pass reads them
            continue
        d_ = (q1 - q0) / ln
        n_ = np.array([-d_[1], d_[0]])
        covered = 0.0
        for sg in segs:                                    # already followed by one piece at this angle?
            a_s, b_s = np.array(sg["p0"], float), np.array(sg["p1"], float)
            ls = np.linalg.norm(b_s - a_s)
            if ls < 1:
                continue
            ds = (b_s - a_s) / ls
            if abs(abs(ds @ d_) - 1) > 1.4e-5:             # more than ~0.3 degree apart (photos bend walls a
                continue                                   # little: a near miss is not "already read")
            if abs((a_s - q0) @ n_) > T / 2 or abs((b_s - q0) @ n_) > T / 2:
                continue
            u = sorted([(a_s - q0) @ d_, (b_s - q0) @ d_])
            covered = max(covered, (min(u[1], ln) - max(u[0], 0)) / ln)
        if covered >= 0.9:
            continue
        for g in groups:                                   # same wall line as a group already found?
            if abs(abs(g["d"] @ d_) - 1) < 3e-4 and abs((q0 - g["q0"]) @ g["n"]) < T and abs((q1 - g["q0"]) @ g["n"]) < T:
                g["pts"] += [q0, q1]
                g["w"] += ln
                break
        else:
            groups.append({"d": d_, "n": n_, "q0": q0, "pts": [q0, q1], "w": ln, "ang": ang_})
    groups.sort(key=lambda g: -g["w"])
    Hh0, Ww0 = full.shape
    for gi, g in enumerate(groups[:48]):
        P_ = np.array(g["pts"])
        pad = int(2 * T + 10)
        x0_, y0_ = max(int(P_[:, 0].min()) - pad, 0), max(int(P_[:, 1].min()) - pad, 0)
        x1_, y1_ = min(int(P_[:, 0].max()) + pad + 1, Ww0), min(int(P_[:, 1].max()) + pad + 1, Hh0)
        sub = full[y0_:y1_, x0_:x1_].astype(np.uint8)
        M, Mi, size = _rot_frame(sub.shape, g["ang"])
        rf = cv2.warpAffine(sub, M, size, flags=cv2.INTER_NEAREST) > 0
        ro = cv2.warpAffine(openings_any[y0_:y1_, x0_:x1_].astype(np.uint8), M, size, flags=cv2.INTER_NEAREST) > 0
        ri = cv2.warpAffine(icon[y0_:y1_, x0_:x1_].astype(np.uint8), M, size, flags=cv2.INTER_NEAREST)
        fsegs, fops = _frame_walls(rf, ro, ri, T)
        back = lambda pt, Mi=Mi, x0_=x0_, y0_=y0_: [float(Mi[0, 0] * pt[0] + Mi[0, 1] * pt[1] + Mi[0, 2] + x0_),
                                                   float(Mi[1, 0] * pt[0] + Mi[1, 1] * pt[1] + Mi[1, 2] + y0_)]
        key = "line{}".format(gi)
        keep = {}
        for k_, sg in enumerate(fsegs):
            e0 = sg["j0"][0] if "j0" in sg else sg["a0"]
            e1 = sg["j1"][0] if "j1" in sg else sg["a1"]
            p0_, p1_ = np.array(back(_hv_point(sg["o"], sg["c"], e0))), np.array(back(_hv_point(sg["o"], sg["c"], e1)))
            ls = np.linalg.norm(p1_ - p0_)
            if ls < 1.5 * T or abs(abs((p1_ - p0_) / ls @ g["d"]) - 1) > 3.5e-4:
                continue                                   # only pieces along this wall line
            mid = (p0_ + p1_) / 2
            if abs((mid - g["q0"]) @ g["n"]) > T:
                continue
            sg.update({"frame": key, "p0": list(p0_), "p1": list(p1_), "o": "a",
                       "j0_hv": "j0" in sg, "j1_hv": "j1" in sg})
            keep[k_] = len(segs)
            segs.append(sg)
            n_local += 1
        for o in fops:
            if o["wall"] in keep:
                fs = fsegs[o["wall"]]
                merged.append(dict(o, wall=keep[o["wall"]], q0=back(_hv_point(fs["o"], fs["c"], o["u0"])),
                                   q1=back(_hv_point(fs["o"], fs["c"], o["u1"]))))
        if keep:
            done_angles.append(g["ang"] % 90)
    if n_local:
        print("  walls read at their own angle: {}".format(n_local))
    # the same wall found in two frames (a straight angled wall + staircase stubs of it, a square column read as
    # a diamond in a 45 degree frame, ...): the piece whose band lies best on the model's wall pixels wins, then
    # the longer one; a piece mostly inside an already accepted wall of another frame is a duplicate
    if done_angles:
        seg_len = lambda sg: np.hypot(sg["p1"][0] - sg["p0"][0], sg["p1"][1] - sg["p0"][1])

        def band(sg, extra=0.0):
            m = np.zeros(full.shape, np.uint8)
            p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
            d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
            n = np.array([-d[1], d[0]]) * (sg["t"] + extra) / 2
            cv2.fillPoly(m, [np.round(np.array([p0 - n, p1 - n, p1 + n, p0 + n])).astype(np.int32)], 1)
            return m

        full_d = cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8))
        for sg in segs:
            m = band(sg)
            sg["_fit"] = float((m & full_d).sum() / max(1, m.sum()))
        bands = {}
        # pieces that lie well on the mask (>= 90 %) first, longest first: one long wall beats a chain of short
        # pieces that each fit their few pixels perfectly (a wall read in a slightly-off angle frame)
        for sg in sorted(segs, key=lambda sg: (-(sg["_fit"] >= 0.9), -seg_len(sg), -sg["_fit"])):
            if sg["frame"] != 0 and (sg["_fit"] < 0.9 or sg["t"] <= 2):   # or a rotation sliver
                sg["drop"] = True        # a chord across a curve, not a straight wall: the tracer follows it
                continue
            m = band(sg)
            area = m.sum()
            other = np.zeros(full.shape, np.uint8)
            for fr, bm in bands.items():
                if fr != sg["frame"]:
                    other |= bm
            ov = (m & other).sum() / area if area else 1.0
            if ov > 0.8 or (ov > 0.5 and seg_len(sg) < 8 * T):
                sg["drop"] = True
                continue
            bm = bands.setdefault(sg["frame"], np.zeros(full.shape, np.uint8))
            bm |= band(sg, T)
        # straight-pass slivers along the stair-stepped edge of an angled wall (1-2 px thick, so they "fit"
        # perfectly and were accepted first): inside an accepted angled wall's band they are part of that wall
        ang_band = np.zeros(full.shape, np.uint8)
        for fr, bm in bands.items():
            if fr != 0:
                ang_band |= bm
        for sg in segs:
            if sg.get("drop") or sg["frame"] != 0 or sg["t"] > 0.5 * T:
                continue
            m = band(sg)
            if m.sum() and (m & ang_band).sum() / m.sum() > 0.6:
                sg["drop"] = True
        for sg in segs:
            sg.pop("_fit", None)
    # every wall must run ON wall pixels for most of its length: a thick wall seen from a slightly different
    # angle leaves a short diagonal "wall" that only crosses the real band (and sticks out of it)
    Hh, Ww = full.shape
    full_dil = cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8))
    for sg in segs:
        if sg.get("drop"):
            continue
        p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
        n_ = max(2, int(np.hypot(*(p1 - p0))))
        ts = np.linspace(0, 1, n_)
        xs = np.clip(np.round(p0[0] + (p1[0] - p0[0]) * ts).astype(int), 0, Ww - 1)
        ys = np.clip(np.round(p0[1] + (p1[1] - p0[1]) * ts).astype(int), 0, Hh - 1)
        on = full_dil[ys, xs].mean()
        if on < 0.6:
            sg["drop"] = True
    _drop_cross_stubs(full, segs, T)
    keep_idx = [i for i, sg in enumerate(segs) if not sg.get("drop")]
    kmap = {i: k for k, i in enumerate(keep_idx)}
    merged = [dict(o, wall=kmap[o["wall"]]) for o in merged if o["wall"] in kmap]
    segs = _join_across([segs[i] for i in keep_idx], T)
    segs_ok = [i for i, sg in enumerate(segs) if not sg.get("drop") and
               np.hypot(sg["p1"][0] - sg["p0"][0], sg["p1"][1] - sg["p0"][1]) >= 1.5 * T]
    if not segs_ok:
        raise RuntimeError("No straight walls found. Try MAX_SIDE = 1024 or 1536, or a cleaner plan image.")
    remap = {i: k for k, i in enumerate(segs_ok)}
    segs = [segs[i] for i in segs_ok]
    merged = [dict(o, wall=remap[o["wall"]]) for o in merged if o["wall"] in remap]
    traced = _join_trace_ends(segs, _trace_leftovers(model_wall, segs, T), T)
    if traced:
        print("  walls traced along the model's mask (curves / irregular pieces): {}".format(len(traced)))
    segs = segs + traced
    n_win = 0
    if "drawn_windows" in ASSIST:
        segs, merged, n_win = _drawn_windows(segs, merged, image, T, full.shape)
    if n_win:
        print("  windows read from the drawing (not marked by the model): {}".format(n_win))

    stairs = []
    for comp, st in _components(icon == STAIRS, 4 * T * T):
        x, y, w, h = [int(v) for v in st[:4]]
        stairs.append({"x0": float(x), "y0": float(y), "x1": float(x + w), "y1": float(y + h),
                       "ox": x, "oy": y, "mask": comp[y:y + h, x:x + w].copy()})
    struct = np.zeros(full.shape, np.uint8)
    for sg in segs:
        p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        n = np.array([-d[1], d[0]]) * sg["t"] / 2
        cv2.fillPoly(struct, [np.round(np.array([p0 - n, p1 - n, p1 + n, p0 + n])).astype(np.int32)], 1)
    # faithfulness, both ways, with 1 px tolerance (edge rounding only):
    #   coverage = share of the model's wall pixels that are inside a vector wall
    #   added    = share of the vector walls' pixels where the model marked no wall and no door / window
    k3 = np.ones((3, 3), np.uint8)
    missed = model_wall & ~(cv2.dilate(struct, k3) > 0)
    extra = (struct > 0) & ~(cv2.dilate((model_wall | openings_any).astype(np.uint8), k3) > 0)
    coverage = 1.0 - missed.sum() / max(1, model_wall.sum())
    added = extra.sum() / max(1, int((struct > 0).sum()))
    return {"T": T, "walls": segs, "openings": merged, "stairs": stairs, "full": struct > 0,
            "model_wall": model_wall, "missed": missed, "coverage": float(coverage),
            "added": float(added), "extra": extra,
            "openings_mask": full & ~wall}


# ----------------------------------------------------------------------------- 2b. dimension solving (OCR)
NUM = re.compile(r"\d+(?:[.,]\d+)?")


_OCR = []


OCR_TILE = 1600          # big sheets are read in overlapping tiles: the text detector's memory grows with the
OCR_OVERLAP = 400        # image it sees (1.6 GB at 4000 px, all at once); text stays at full resolution
OCR_TILE_FROM = 2600     # longest side above which tiles are used (normal uploads are read in one go)


DEEPSEEK_OCR_URL = "https://api.deepseek.com/v1/tools/ocr"
DEEPSEEK_REF = re.compile(r"<｜ref｜>(.*?)<｜/ref｜>\s*<｜box｜>\s*\[\[([^\]]*)\]\]\s*<｜/box｜>", re.S)


def parse_deepseek_ocr(text, W, H):
    """DeepSeek 'rich_layout_recognition' page text -> RapidOCR-style [(quad, text, conf)].
    Each block is <｜ref｜>text<｜/ref｜><｜box｜>[[x1, y1, x2, y2]]<｜/box｜>, coordinates 0-1000 of the page.
    A block holding several lines is split into one box per line (rows of equal height)."""
    out = []
    for m in DEEPSEEK_REF.finditer(text or ""):
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))[:4]]
        if len(nums) < 4:
            continue
        x1, y1, x2, y2 = nums[0] * W / 1000, nums[1] * H / 1000, nums[2] * W / 1000, nums[3] * H / 1000
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        lines = [ln.strip() for ln in re.sub(r"<[^>]+>", " ", m.group(1)).splitlines() if ln.strip()]
        if not lines:
            continue
        vertical = (y2 - y1) > 1.6 * (x2 - x1) and len(lines) == 1
        rows = 1 if vertical else len(lines)
        for i, ln in enumerate(lines if rows > 1 else [" ".join(lines)]):
            a, b = y1 + (y2 - y1) * i / rows, y1 + (y2 - y1) * (i + 1) / rows
            out.append(([[x1, a], [x2, a], [x2, b], [x1, b]], ln, 0.9))
    return out


class DeepSeekOCR:
    """The DeepSeek OCR API behind RapidOCR's call shape: ocr(bgr) -> ([(quad, text, conf)], None).
    Any failure (no key, network, timeout, error body) reads that image with the local RapidOCR instead,
    so a plan never fails because the API did."""
    parallel = 6                                  # tiles of a big sheet are sent at once (account limit: 15)

    def __init__(self, key, fallback, timeout=90, tile_from=OCR_TILE_FROM):
        self.key, self.fallback, self.timeout, self.tile_from = key, fallback, timeout, tile_from
        self.calls = self.failures = 0

    def _post(self, png):
        import json as _json
        import urllib.request as _rq
        import uuid as _uuid
        bnd = "----planforge" + _uuid.uuid4().hex
        body = ("--{b}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nrich_layout_recognition\r\n"
                "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"plan.png\"\r\n"
                "Content-Type: image/png\r\n\r\n").format(b=bnd).encode() + png + "\r\n--{}--\r\n".format(bnd).encode()
        req = _rq.Request(DEEPSEEK_OCR_URL, data=body, method="POST",
                          headers={"Authorization": "Bearer " + self.key,
                                   "Content-Type": "multipart/form-data; boundary=" + bnd})
        with _rq.urlopen(req, timeout=self.timeout) as r:
            data = _json.loads(r.read().decode("utf-8").strip())
        if "error" in data:
            raise RuntimeError(data["error"].get("message", "OCR error"))
        return data

    def __call__(self, bgr):
        import cv2 as _cv2
        H, W = bgr.shape[:2]
        self.calls += 1
        try:
            ok, png = _cv2.imencode(".png", bgr)
            data = self._post(png.tobytes())
            pages = data.get("pages") or []
            return parse_deepseek_ocr(pages[0].get("text", "") if pages else "", W, H), None
        except Exception as e:                    # noqa: BLE001 - any API trouble -> read it locally
            self.failures += 1
            print("  DeepSeek OCR failed ({}); reading with RapidOCR".format(str(e)[:120]))
            return self.fallback()(bgr)


def _rapid():
    if not _OCR:                                  # one engine per process: creating it loads three ONNX models
        from rapidocr_onnxruntime import RapidOCR
        _OCR.append(RapidOCR())
    return _OCR[0]


OCRSPACE_URL = "https://api.ocr.space/parse/image"
OCRSPACE_MAX_BYTES = 1024 * 1024 - 2048      # free key: 1 MB per file (multipart overhead kept aside)


def parse_ocrspace(data):
    """OCR.space JSON (isOverlayRequired) -> RapidOCR-style [(quad, text, conf)].
    A line is split where the gap between two words is wider than ~1.5 text heights, so two dimensions on one
    row ('3600      4200') become two texts with their own boxes."""
    out = []
    for page in data.get("ParsedResults") or []:
        for line in ((page.get("TextOverlay") or {}).get("Lines") or []):
            words = sorted(line.get("Words") or [], key=lambda w: float(w.get("Left", 0)))
            groups, cur = [], []
            for w in words:
                if not str(w.get("WordText", "")).strip():
                    continue
                if cur:
                    p = cur[-1]
                    gap = float(w["Left"]) - (float(p["Left"]) + float(p["Width"]))
                    hgt = max(float(p["Height"]), float(w["Height"]), 1.0)
                    if gap > 1.5 * hgt:
                        groups.append(cur)
                        cur = []
                cur.append(w)
            if cur:
                groups.append(cur)
            for g in groups:
                x0 = min(float(w["Left"]) for w in g)
                y0 = min(float(w["Top"]) for w in g)
                x1 = max(float(w["Left"]) + float(w["Width"]) for w in g)
                y1 = max(float(w["Top"]) + float(w["Height"]) for w in g)
                txt = " ".join(str(w["WordText"]).strip() for w in g)
                out.append(([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], txt, 0.85))
    return out


def _encode_under(bgr, limit):
    """PNG if it fits, else JPEG at falling quality, else a smaller copy. Returns (bytes, name, factor)."""
    import cv2 as _cv2
    ok, buf = _cv2.imencode(".png", bgr, [_cv2.IMWRITE_PNG_COMPRESSION, 9])
    if ok and len(buf) <= limit:
        return buf.tobytes(), "plan.png", 1.0
    gray = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    ok, buf = _cv2.imencode(".png", gray, [_cv2.IMWRITE_PNG_COMPRESSION, 9])
    if ok and len(buf) <= limit:
        return buf.tobytes(), "plan.png", 1.0
    for q in (90, 80, 70, 60):
        ok, buf = _cv2.imencode(".jpg", gray, [_cv2.IMWRITE_JPEG_QUALITY, q])
        if ok and len(buf) <= limit:
            return buf.tobytes(), "plan.jpg", 1.0
    f = 0.8
    while f > 0.3:
        small = _cv2.resize(gray, None, fx=f, fy=f, interpolation=_cv2.INTER_AREA)
        ok, buf = _cv2.imencode(".jpg", small, [_cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok and len(buf) <= limit:
            return buf.tobytes(), "plan.jpg", f
        f *= 0.8
    raise ValueError("image does not fit the OCR.space size limit")


class OCRSpaceOCR:
    """The free OCR.space API behind RapidOCR's call shape: ocr(bgr) -> ([(quad, text, conf)], None).
    Engine 2, word boxes on. The image is also read turned 90 degrees, so vertical dimension text is found;
    those texts are kept only where the upright read found nothing. Any failure (no key, network, daily limit,
    error reply) reads that image with the local RapidOCR instead."""
    parallel = 3                                  # free key: 60 requests a minute

    def __init__(self, key, fallback, timeout=60, tile_from=OCR_TILE_FROM, rotated=True, engine="2"):
        self.key, self.fallback, self.timeout, self.tile_from = key, fallback, timeout, tile_from
        self.rotated, self.engine = rotated, engine
        self.calls = self.failures = 0

    def _post(self, payload, name):
        import json as _json
        import urllib.request as _rq
        import uuid as _uuid
        bnd = "----planforge" + _uuid.uuid4().hex
        fields = {"apikey": self.key, "OCREngine": self.engine, "isOverlayRequired": "true", "scale": "true",
                  "detectOrientation": "false", "language": "eng"}
        body = b"".join("--{}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n{}\r\n".format(bnd, k, v).encode()
                        for k, v in fields.items())
        body += ("--{}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{}\"\r\n"
                 "Content-Type: application/octet-stream\r\n\r\n").format(bnd, name).encode()
        body += payload + "\r\n--{}--\r\n".format(bnd).encode()
        req = _rq.Request(OCRSPACE_URL, data=body, method="POST",
                          headers={"Content-Type": "multipart/form-data; boundary=" + bnd})
        with _rq.urlopen(req, timeout=self.timeout) as r:
            raw = r.read().decode("utf-8", "replace").strip()
        try:
            data = _json.loads(raw)
        except ValueError:                        # the daily-limit reply is plain text
            raise RuntimeError(raw[:160])
        if not isinstance(data, dict):
            raise RuntimeError(str(data)[:160])
        if data.get("IsErroredOnProcessing") or str(data.get("OCRExitCode")) not in ("1", "2"):
            msg = data.get("ErrorMessage") or data.get("ErrorDetails") or "OCR error"
            raise RuntimeError(" ".join(msg) if isinstance(msg, list) else str(msg))
        return data

    def _read(self, bgr):
        payload, name, f = _encode_under(bgr, OCRSPACE_MAX_BYTES)
        res = parse_ocrspace(self._post(payload, name))
        if f != 1.0:
            res = [([[x / f, y / f] for x, y in q], t, c) for q, t, c in res]
        return res

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        self.calls += 1
        try:
            res = self._read(bgr)
            if self.rotated:
                rot = np.ascontiguousarray(np.rot90(bgr, 1))          # counter-clockwise: text read bottom-up
                taken = [(min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q))
                         for q, _, _ in res]
                for q, t, c in self._read(rot):
                    # a point (u, v) of the turned image is (W - 1 - v, u) on the page
                    pts = [[W - 1 - v, u] for u, v in q]
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    bx = (min(xs), min(ys), max(xs), max(ys))
                    if (bx[3] - bx[1]) < 1.2 * (bx[2] - bx[0]):           # only texts that run up the page
                        continue
                    if any(bx[0] < b[2] and b[0] < bx[2] and bx[1] < b[3] and b[1] < bx[3] for b in taken):
                        continue
                    # corners listed so the box reads like RapidOCR's vertical boxes (tall, text bottom-up)
                    res.append(([[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]], t, c))
            return res, None
        except Exception as e:                    # noqa: BLE001 - any API trouble -> read it locally
            self.failures += 1
            print("  OCR.space failed ({}); reading with RapidOCR".format(str(e)[:120]))
            return self.fallback()(bgr)


def default_ocr():
    """PLANFORGE_OCR picks who reads the text on a plan:
         ocrspace  (+ OCRSPACE_API_KEY)  the free OCR.space API
         deepseek  (+ DEEPSEEK_API_KEY)  the DeepSeek OCR API
         anything else, or no key        RapidOCR on this machine
    Remote readers fall back to RapidOCR for any image they fail on."""
    import os as _os
    which = _os.environ.get("PLANFORGE_OCR", "rapid").strip().lower()
    tile_from = int(_os.environ.get("PLANFORGE_OCR_TILE_FROM", OCR_TILE_FROM))
    timeout = float(_os.environ.get("PLANFORGE_OCR_TIMEOUT", "60" if which == "ocrspace" else "90"))
    if which == "ocrspace":
        key = _os.environ.get("OCRSPACE_API_KEY", "").strip()
        if key:
            if not _REMOTE:
                _REMOTE.append(OCRSpaceOCR(key, _rapid, timeout, tile_from,
                                           _os.environ.get("PLANFORGE_OCR_ROTATED", "1") != "0",
                                           _os.environ.get("PLANFORGE_OCRSPACE_ENGINE", "2")))
                print("  OCR: OCR.space API (RapidOCR when it fails)")
            return _REMOTE[0]
    if which == "deepseek":
        key = _os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if key:
            if not _REMOTE:
                _REMOTE.append(DeepSeekOCR(key, _rapid, timeout, tile_from))
                print("  OCR: DeepSeek OCR API (RapidOCR when it fails)")
            return _REMOTE[0]
    return _rapid()


_REMOTE = []


def _ocr_tiled(ocr, bgr):
    """RapidOCR on the whole image, or tile by tile for big sheets. A text found in two tiles is kept from the
    tile whose core (the tile minus half the overlap) holds its centre."""
    H, W = bgr.shape[:2]
    if max(H, W) <= getattr(ocr, "tile_from", OCR_TILE_FROM):
        res, _ = ocr(np.ascontiguousarray(bgr))
        return list(res or [])
    step = OCR_TILE - OCR_OVERLAP
    xs = list(range(0, max(W - OCR_TILE, 0) + 1, step)) or [0]
    ys = list(range(0, max(H - OCR_TILE, 0) + 1, step)) or [0]
    if xs[-1] + OCR_TILE < W:
        xs.append(W - OCR_TILE)
    if ys[-1] + OCR_TILE < H:
        ys.append(H - OCR_TILE)
    jobs = []
    for y0 in ys:
        for x0 in xs:
            tile = np.ascontiguousarray(bgr[y0:y0 + OCR_TILE, x0:x0 + OCR_TILE])
            if tile.min() > 200:                      # blank paper: nothing to read
                continue
            jobs.append((x0, y0, tile))
    if getattr(ocr, "parallel", 0) > 1 and len(jobs) > 1:      # a remote reader: send the tiles at once
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(ocr.parallel, len(jobs))) as ex:
            results = list(ex.map(lambda j: ocr(j[2])[0], jobs))
    else:
        results = [ocr(j[2])[0] for j in jobs]
    out = []
    for (x0, y0, tile), res in zip(jobs, results):
        h_, w_ = tile.shape[:2]
        cx0 = x0 + (OCR_OVERLAP / 2 if x0 > 0 else 0)
        cx1 = x0 + w_ - (OCR_OVERLAP / 2 if x0 + w_ < W else 0)
        cy0 = y0 + (OCR_OVERLAP / 2 if y0 > 0 else 0)
        cy1 = y0 + h_ - (OCR_OVERLAP / 2 if y0 + h_ < H else 0)
        for box, txt, conf in res or []:
            b = [[float(px) + x0, float(py) + y0] for px, py in box]
            cx, cy = sum(q[0] for q in b) / 4, sum(q[1] for q in b) / 4
            if cx0 <= cx < cx1 and cy0 <= cy < cy1:
                out.append((b, txt, conf))
    return out


def ocr_tokens(img_rgb, ocr=None):
    """Run the OCR (RapidOCR, or the DeepSeek API when set); split multi-number boxes ('5.00 11.00') into separate
    tokens with estimated centres."""
    if ocr is None:
        ocr = default_ocr()
    elif ocr == "local":                  # small re-reads (zoomed stair crops) stay on this machine
        ocr = _rapid()
    res = _ocr_tiled(ocr, img_rgb[:, :, ::-1])
    toks = []
    res = list(res or [])
    used = set()
    joined = []
    for i, (box, txt, conf) in enumerate(res):                  # 'W x' on one line, 'D' on the next
        if i in used:
            continue
        if re.search(r"\d\s*(?:m|mm|cm)?\s*[xX×]\s*$", txt.strip()):
            b = np.array(box, float)
            h = b[:, 1].max() - b[:, 1].min()
            cx = b[:, 0].mean()
            best = None
            for j, (box2, txt2, conf2) in enumerate(res):
                if j == i or j in used or not re.match(r"^\s*\d", txt2):
                    continue
                b2 = np.array(box2, float)
                dy = b2[:, 1].min() - b[:, 1].max()
                if -0.3 * h <= dy <= 1.5 * h and abs(b2[:, 0].mean() - cx) <= 2.5 * h:
                    if best is None or dy < best[0]:
                        best = (dy, j, b2, txt2, conf2)
            if best:
                _, j, b2, txt2, conf2 = best
                used.add(j)
                joined.append((np.vstack([b, b2]).tolist(), txt.strip() + " " + txt2.strip(), min(conf, conf2)))
                continue
        joined.append((box, txt, conf))
    for box, txt, conf in joined:
        b = np.array(box, float)
        x0, x1, y0, y1 = b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max()
        vertical_text = (y1 - y0) > 1.6 * (x1 - x0) and len(txt) > 2
        n = max(len(txt), 1)
        nums = list(NUM.finditer(txt))
        letters = sum(ch.isalpha() for ch in txt)
        size = parse_size(txt)
        if size:
            toks.append({"kind": "size", "value": size, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
                         "text": txt.strip(), "raw": txt, "conf": float(conf)})
        elif re.fullmatch(r"\s*\(\s*\d{1,3}\s*\)\s*", txt):       # room numbers '(10)' are not dimensions
            toks.append({"kind": "label", "text": txt, "raw": txt, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
                         "h": float(y1 - y0), "conf": float(conf)})
        elif nums and letters <= 1 and not re.search(r"[xX×]", txt):
            for m in nums:
                f = (m.start() + m.end()) / 2 / n
                cx, cy = (x0 + f * (x1 - x0), (y0 + y1) / 2) if not vertical_text else \
                         ((x0 + x1) / 2, y1 - f * (y1 - y0))
                toks.append({"kind": "num", "value": float(m.group().replace(",", ".")), "x": cx, "y": cy,
                             "text": m.group(), "raw": txt, "conf": float(conf),
                             "h": float(min(y1 - y0, x1 - x0) if vertical_text else (y1 - y0))})
        elif letters >= 2:
            toks.append({"kind": "label", "text": txt, "raw": txt, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
                         "h": float(min(y1 - y0, x1 - x0) if vertical_text else (y1 - y0)), "conf": float(conf)})
    return toks


QUOTES = "'\"°′″`’”"


def parse_length(side):
    """One length from OCR text: feet-inches (14'-0\", 8-6\", 12 -5\") or metric (3.60, 360, 3600)."""
    nums = re.findall(r"\d+(?:\.\d+)?", side)
    if not nums or len(nums) > 2:
        return None
    imperial = any(c in side for c in QUOTES) or (len(nums) == 2 and "." not in "".join(nums))
    if imperial:
        ft = float(nums[0])
        inch = float(nums[1]) if len(nums) == 2 else 0.0
        if inch >= 12 or ft > 150:
            return None
        return (ft + inch / 12.0) * 0.3048
    v = float(nums[0])
    return v if v < 40 else (v / 100 if v < 1000 else v / 1000)


UNIT_WORDS = re.compile(r"(?<=\d)\s*(?:mm|cm|mtrs?|m)(?=\s*[xX×]|\b)\.?", re.I)


def parse_size(text):
    """'W x D' room-size label -> (a_m, b_m) or None.  '3.66 m x 4.88 m', '12'0\" x 10'6\"', '3600 X 4200'."""
    unit = re.search(r"\d\s*(mm|cm)\b", text, re.I)
    text = UNIT_WORDS.sub("", text)
    parts = re.split(r"\s*[xX×]\s*", text.strip())
    if len(parts) != 2 or sum(ch.isalpha() for ch in text if ch not in "xX") > 0:
        return None
    a, b = parse_length(parts[0]), parse_length(parts[1])
    if unit and a and b and unit.group(1).lower() == "cm" and a > 40:
        a, b = a / 100.0, b / 100.0
    if a and b and 0.6 <= a <= 40 and 0.6 <= b <= 40:
        return (a, b)
    return None


def _unit_factor(values):
    """Plans write metres (3.00), centimetres (300) or millimetres (3000). Return factor to metres."""
    v = np.median(values)
    return 1.0 if v < 40 else (0.01 if v < 400 else 0.001)


def _room_constraints(struct, segs, T, toks, gx, gy):
    """Room-size labels -> clear sizes. Rays are cast from the label to the walls around it
    (works for rooms whose doors leave gaps). Returns measurements between wall centre-lines (px)."""
    sizes = [t for t in toks if t["kind"] == "size"]
    if not sizes or struct is None:
        return []
    H, W = struct.shape

    def thick(o, c):
        ts = [sg["t"] for sg in segs if sg["o"] == o and abs(sg["c"] - c) < 0.75 * T]
        return float(np.median(ts)) if ts else T

    def ray(x, y, dx, dy):
        while 0 <= x < W and 0 <= y < H:
            if struct[y, x]:
                return x, y
            x += dx; y += dy
        return None

    def span(x, y, horizontal):
        """Most common wall-to-wall distance over several parallel rays near (x, y)."""
        found = []
        for off in np.linspace(-4 * T, 4 * T, 9):
            if horizontal:
                yy = int(round(y + off))
                a, b = ray(int(x), yy, -1, 0), ray(int(x), yy, 1, 0)
                if a and b:
                    found.append((a[0], b[0]))
            else:
                xx = int(round(x + off))
                a, b = ray(xx, int(y), 0, -1), ray(xx, int(y), 0, 1)
                if a and b:
                    found.append((a[1], b[1]))
        if len(found) < 3:
            return None
        lens = np.array([q - p for p, q in found])
        med = np.median(lens)
        agree = [f for f, l in zip(found, lens) if abs(l - med) <= 2]
        if len(agree) < 3:
            return None                                  # rays disagree (door gap, odd shape)
        return int(np.median([p for p, _ in agree])), int(np.median([q for _, q in agree]))

    out = []
    for t in sizes:
        sx, sy = span(t["x"], t["y"], True), span(t["x"], t["y"], False)
        if not sx or not sy:
            continue
        w, h = sx[1] - sx[0] - 1, sy[1] - sy[0] - 1      # clear size in px (between wall faces)
        if w < 2 * T or h < 2 * T:
            continue
        a, b = t["value"]
        if abs(np.log((a / w) / (b / h))) > abs(np.log((b / w) / (a / h))):
            a, b = b, a                                  # label order is not always W x D
        if abs(np.log((a / w) / (b / h))) > 0.08:
            continue                                     # proportions disagree -> wrong region
        for ax, (p0, p1), clear, cpx, g, o in (("x", sx, a, w, gx, "v"), ("y", sy, b, h, gy, "h")):
            lo = [i for i, q in enumerate(g) if q <= p0 + 1 and p0 - q <= 1.5 * T]
            hi = [i for i, q in enumerate(g) if q >= p1 - 1 and q - p1 <= 1.5 * T]
            if lo and hi and hi[0] > lo[-1]:
                i, j = lo[-1], hi[0]
                out.append({"axis": ax, "i": i, "j": j, "clear": clear, "clear_px": cpx,
                            "half_t_px": (thick(o, g[i]) + thick(o, g[j])) / 2, "text": t["text"]})
    return out


def solve(grid_x, grid_y, bbox, toks, struct=None, segs=None, T=6.0):
    """Exact grid positions from written dimension chains and room-size labels.
    Conflicting measurements are rejected instead of distorting the model."""
    grids = {"x": list(grid_x), "y": list(grid_y)}
    # a plan with no vertical (or no horizontal) wall at all - every wall at an angle - has no grid lines on
    # that axis: one anchor at the building's edge, the measured scale everywhere (no per-grid corrections)
    for ax, lo in (("x", bbox[0]), ("y", bbox[1])):
        if not grids[ax]:
            grids[ax] = [float(lo)]
    cons = []
    # ---- (a) dimension chains written outside the building
    nums = [t for t in toks if t["kind"] == "num" and t["value"] > 0]
    chain_ratios = []
    if nums:
        f = _unit_factor([t["value"] for t in nums])
        bx0, by0, bx1, by1 = bbox
        pad = 0.02 * max(bx1 - bx0, by1 - by0)
        for t in nums:
            outside_lr = t["x"] < bx0 - pad or t["x"] > bx1 + pad
            outside_tb = t["y"] < by0 - pad or t["y"] > by1 + pad
            ax = "x" if (outside_tb and not outside_lr) else ("y" if (outside_lr and not outside_tb) else None)
            if ax is None:
                continue
            g, c = grids[ax], (t["x"] if ax == "x" else t["y"])
            pairs = [(i, j) for i in range(len(g)) for j in range(i + 1, len(g))
                     if abs((g[i] + g[j]) / 2 - c) <= 0.2 * (g[j] - g[i]) + 15]
            for i, j in pairs:
                chain_ratios.append(t["value"] * f / (g[j] - g[i]))
            cons.append({"kind": "dim", "axis": ax, "tok": t, "d": t["value"] * f, "pairs": pairs})
    # ---- (b) room-size labels
    rooms = _room_constraints(struct, segs or [], T, toks, grids["x"], grids["y"])
    room_ratios = [r["clear"] / r["clear_px"] for r in rooms]

    def consensus(r):
        r = np.array(r)
        if len(r) == 0:
            return None, 0
        sup = [(np.abs(np.log(r / q)) < 0.03).sum() for q in r]
        best = r[int(np.argmax(sup))]
        sel = r[np.abs(np.log(r / best)) < 0.03]
        return float(np.median(sel)), len(sel)

    s_chain, n_chain = consensus(chain_ratios)
    s_room, n_room = consensus(room_ratios)
    if n_chain >= 2:
        s, source = s_chain, "written dimension chains"
    elif n_room >= 2:
        s, source = s_room, "room-size labels"
    elif n_chain or n_room:
        s, source = (s_chain or s_room), "single measurement (low confidence)"
    else:
        return None

    out = {"scale_m_per_px": s, "source": source, "axes": {}, "report": []}
    for ax in ("x", "y"):
        g = grids[ax]
        n = len(g)
        eqs = []                                   # (i, j, d, report-entry)
        for c in cons:
            if c["axis"] != ax:
                continue
            best = None
            for i, j in c["pairs"]:
                L = g[j] - g[i]
                err = abs(s * L - c["d"]) / c["d"]
                cost = err + 0.3 * abs((g[i] + g[j]) / 2 - (c["tok"]["x"] if ax == "x" else c["tok"]["y"])) / L
                if err < 0.08 and (best is None or cost < best[0]):
                    best = (cost, i, j)
            if best:
                eqs.append([best[1], best[2], c["d"], {"kind": "dimension", "axis": ax, "text": c["tok"]["text"],
                                                       "written_m": round(c["d"], 4)}])
        for r in rooms:
            if r["axis"] != ax:
                continue
            d = r["clear"] + r["half_t_px"] * s
            if abs(s * (g[r["j"]] - g[r["i"]]) - d) / d < 0.08:
                eqs.append([r["i"], r["j"], d, {"kind": "room clear size", "axis": ax, "text": r["text"],
                                                "written_m": round(r["clear"], 4), "half_t_m": r["half_t_px"] * s}])
        active = list(range(len(eqs)))
        rejected = []
        for _ in range(len(eqs) + 1):
            rows, rhs, w = [], [], []
            for k in active:
                i, j, d, _ = eqs[k]
                r_ = np.zeros(n); r_[j], r_[i] = 1, -1
                rows.append(r_); rhs.append(d); w.append(1.0)
            for k in range(1, n):
                r_ = np.zeros(n); r_[k], r_[k - 1] = 1, -1
                rows.append(r_); rhs.append(s * (g[k] - g[k - 1])); w.append(0.02)
            r_ = np.zeros(n); r_[0] = 1; rows.append(r_); rhs.append(0.0); w.append(10.0)
            A, b, W = np.array(rows), np.array(rhs), np.array(w)
            sol = np.linalg.lstsq(A * W[:, None], b * W, rcond=None)[0] if n else np.array([])
            res = [(abs(sol[eqs[k][1]] - sol[eqs[k][0]] - eqs[k][2]), k) for k in active]
            if not res:                                                  # no written dimension on this axis
                break
            worst = max(res)
            if worst[0] > max(0.02, 0.01 * eqs[worst[1]][2]):
                active.remove(worst[1]); rejected.append(worst[1])   # conflicts with the others
            else:
                break
        # never allow a distorted grid: spacing must stay within 20% of the global scale
        if n > 1 and np.any(np.abs(np.log(np.maximum(np.diff(sol), 1e-9) / (s * np.maximum(np.diff(g), 1e-9)))) > 0.2):
            sol = np.array([(q - g[0]) * s for q in g])
            out["report"].append({"axis": ax, "text": "grid", "status": "distorted -> uniform scale used"})
        out["axes"][ax] = {"px": g, "m": sol.tolist(), "n_dims": len(active)}
        for k, (i, j, d, rep) in enumerate(eqs):
            got = sol[j] - sol[i]
            rep = dict(rep)
            if "half_t_m" in rep:
                got -= rep.pop("half_t_m")
                d = rep["written_m"]
            rep.update({"model_m": round(float(got), 4), "error_mm": round((got - d) * 1000, 1),
                        "status": "rejected (conflicts)" if k in rejected else
                        ("ok" if abs(got - d) < 0.005 else "conflict")})
            out["report"].append(rep)
    return out


def make_mapper(sol, axis):
    """px -> metres. Exact at grid lines, linear in between, measured scale outside."""
    px = np.array(sol["axes"][axis]["px"], float)
    m = np.array(sol["axes"][axis]["m"], float)
    s = sol["scale_m_per_px"]

    def f(v):
        v = np.asarray(v, float)
        if len(px) == 0:
            return v * s
        if len(px) == 1:
            return m[0] + (v - px[0]) * s
        out = np.interp(v, px, m)
        out = np.where(v < px[0], m[0] + (v - px[0]) * s, out)
        out = np.where(v > px[-1], m[-1] + (v - px[-1]) * s, out)
        return out
    return f


# ----------------------------------------------------------------------------- furniture detector helpers
# FloorPlanCAD classes we train on (where doors / windows / stairs / walls are comes from the floor-plan model)
FURN_CLASSES = ["bed", "sofa", "chair", "table", "bedside_cupboard", "tv_cabinet", "half_height_cabinet",
                "high_cabinet", "wardrobe", "sink", "bath", "bath_tub", "toilet", "squat_toilet", "urinal",
                "gas_stove", "refrigerator", "washing_machine"]
# door kinds the same detector learns (FloorPlanCAD + ArchCAD symbols). The floor-plan model says where a door
# is and how wide; the detector box on that door says which kind (picks the Revit family / IFC operation type)
DOOR_TYPES = ["single_door", "double_door", "sliding_door", "parent_child_door"]
DET_CLASSES = FURN_CLASSES + DOOR_TYPES
ZOOM_FACTORS = (0.75, 1.0, 1.4)
# typical real sizes (long side, metres) used to measure the drawing scale of the dataset
TYPICAL_LONG_M = {"bed": 2.0, "toilet": 0.7, "bath_tub": 1.7, "sofa": 2.0, "refrigerator": 0.7}


def norm_label(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def to_rgb_white(img):
    """PNG with alpha -> RGB on white (FloorPlanCAD renders are 4-channel)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)).astype(np.uint8)
    return img


def det_to_obb(bbox, mask, W, H):
    """FiftyOne detection (normalised [x,y,w,h] + cropped mask) -> 4 corner points in pixels.
    The rotated rectangle is fitted to the drawn strokes, so it follows the furniture's rotation."""
    bx, by, bw, bh = [float(v) for v in bbox]
    x0, y0, w, h = bx * W, by * H, bw * W, bh * H
    pts = None
    if mask is not None:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[..., 0]
        ys, xs = np.nonzero(m)
        if len(xs) >= 5:
            sx, sy = w / m.shape[1], h / m.shape[0]
            pts = np.stack([x0 + (xs + 0.5) * sx, y0 + (ys + 0.5) * sy], 1).astype(np.float32)
    if pts is None:
        pts = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], np.float32)
    rect = cv2.minAreaRect(pts)
    (cw, ch) = rect[1]
    if cw < 2 or ch < 2:                     # degenerate -> axis-aligned box
        rect = ((x0 + w / 2, y0 + h / 2), (max(w, 2), max(h, 2)), 0.0)
    return cv2.boxPoints(rect), rect


def obb_line(cls_id, corners, W, H):
    c = np.clip(corners, 0, [W - 1, H - 1]) / [W, H]
    return "{} ".format(cls_id) + " ".join("{:.6f}".format(v) for v in c.reshape(-1))


def write_sample(img_path, dets, out_img, out_lbl, stats):
    """dets: list of (label, bbox, mask). Writes RGB jpg + YOLO-OBB label file. Returns #objects."""
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return 0
    img = to_rgb_white(img)
    H, W = img.shape[:2]
    lines = []
    for label, bbox, mask in dets:
        lab = norm_label(label)
        if lab not in DET_CLASSES:
            continue
        corners, rect = det_to_obb(bbox, mask, W, H)
        lines.append(obb_line(DET_CLASSES.index(lab), corners, W, H))
        stats.setdefault(lab, []).append(max(rect[1]))
    cv2.imwrite(out_img, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(out_lbl, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def dataset_px_per_m(stats):
    """Drawing scale of the dataset from typical object sizes (median of several classes)."""
    est = [np.median(stats[k]) / v for k, v in TYPICAL_LONG_M.items() if len(stats.get(k, [])) >= 20]
    return float(np.median(est)) if est else None


# ----------------------------------------------------------------------------- inference on a plan
def _onnx_names(sess):
    import ast
    return ast.literal_eval(sess.get_modelmeta().custom_metadata_map.get("names", "{}"))


def _obb_onnx(sess, crop_rgb, conf):
    """Ultralytics YOLO-OBB exported to ONNX: output (1, 4 + classes + 1, N) = cx, cy, w, h, class scores, angle (rad).
    Returns [(corners 4x2 in crop px, class id, score)]; overlaps are merged later by rotated_nms."""
    x = np.ascontiguousarray((crop_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]          # (4 + nc + 1, N)
    nc = out.shape[0] - 5
    scores = out[4:4 + nc]
    cls = scores.argmax(0)
    sc = scores[cls, np.arange(scores.shape[1])]
    keep = np.nonzero(sc >= conf)[0]
    if len(keep) > 1:                                  # same NMS Ultralytics applies (rotated, per class)
        rects = [((float(out[0, k]), float(out[1, k])), (float(out[2, k]), float(out[3, k])),
                  float(np.degrees(out[4 + nc, k]))) for k in keep]
        sel = []
        for c_ in np.unique(cls[keep]):
            idx = [j for j, k in enumerate(keep) if cls[k] == c_]
            r = cv2.dnn.NMSBoxesRotated([rects[j] for j in idx], [float(sc[keep[j]]) for j in idx], conf, 0.7)
            sel += [idx[int(j)] for j in np.array(r).reshape(-1)]
        keep = keep[sorted(sel)]
    res = []
    for k in keep:
        cx, cy, w, h = out[:4, k]
        a = float(out[4 + nc, k])
        c, s_ = np.cos(a), np.sin(a)
        dx, dy = np.array([c, s_]) * w / 2, np.array([-s_, c]) * h / 2
        ctr = np.array([cx, cy])
        res.append((np.array([ctr + dx + dy, ctr + dx - dy, ctr - dx - dy, ctr - dx + dy]), int(cls[k]), float(sc[k])))
    return res


def detect_furniture(model, img_rgb, plan_px_per_m, train_px_per_m, conf=0.35, tile=1024, overlap=0.25,
                     zooms=None, roi=None):
    """Rescale the plan so furniture has its training size, run tiled OBB detection, merge.
    zooms: factors of the training scale (default ZOOM_FACTORS); roi: (x0, y0, x1, y1) in image px to search
    (the building), None = whole sheet. Tiles with almost no ink are skipped.
    Returns list of dicts in ORIGINAL image pixels: cls, conf, corners(4x2)."""
    names = model.names if hasattr(model, "names") else _onnx_names(model)
    ox, oy = 0, 0
    if roi is not None:
        Hi, Wi = img_rgb.shape[:2]
        x0_, y0_, x1_, y1_ = [int(round(v)) for v in roi]
        x0_, y0_, x1_, y1_ = max(x0_, 0), max(y0_, 0), min(x1_, Wi), min(y1_, Hi)
        if x1_ - x0_ > 16 and y1_ - y0_ > 16:
            img_rgb, ox, oy = img_rgb[y0_:y1_, x0_:x1_], x0_, y0_
    base = train_px_per_m / plan_px_per_m if (train_px_per_m and plan_px_per_m) else 1.0
    scales = [base * f for f in (zooms or ZOOM_FACTORS)]   # several zooms, merged below
    found = []
    for s in scales:
        s = float(np.clip(s, 0.2, 6.0))
        im = cv2.resize(img_rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        H, W = im.shape[:2]
        step = int(tile * (1 - overlap))
        ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
        xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
        if ys[-1] + tile < H:
            ys.append(max(H - tile, 0))
        if xs[-1] + tile < W:
            xs.append(max(W - tile, 0))
        for y0 in ys:
            for x0 in xs:
                crop = np.full((tile, tile, 3), 255, np.uint8)
                c = im[y0:y0 + tile, x0:x0 + tile]
                if (c.min(axis=2) < 160).mean() < 0.002:       # blank paper: nothing to detect, skip the pass
                    continue
                crop[:c.shape[0], :c.shape[1]] = c
                if hasattr(model, "run"):                     # ONNX Runtime session
                    boxes = _obb_onnx(model, crop, conf)
                else:
                    res = model.predict(crop[:, :, ::-1], imgsz=tile, conf=conf, verbose=False)[0]
                    if res.obb is None or len(res.obb) == 0:
                        continue
                    pts_ = res.obb.xyxyxyxy.cpu().numpy()
                    boxes = [(pts_[k].reshape(4, 2), int(res.obb.cls[k]), float(res.obb.conf[k])) for k in range(len(pts_))]
                for p, ci, cf in boxes:
                    cx, cy = p[:, 0].mean(), p[:, 1].mean()
                    # ignore detections centred in the overlap margin of an inner tile edge
                    m = tile * overlap / 2
                    if (x0 > 0 and cx < m) or (y0 > 0 and cy < m) or \
                       (x0 + tile < W and cx > tile - m) or (y0 + tile < H and cy > tile - m):
                        continue
                    found.append({"cls": names[int(ci)], "conf": float(cf), "corners": (p + [x0, y0]) / s + [ox, oy]})
    return rotated_nms(found)


def rotated_nms(dets, iou_thr=0.4):
    from shapely.geometry import Polygon
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep = []
    for d in dets:
        p = Polygon(d["corners"]).buffer(0)
        if p.area <= 0:
            continue
        ok = True
        for k in keep:
            q = k["_poly"]
            inter = p.intersection(q).area
            if inter / (p.area + q.area - inter + 1e-9) > iou_thr or inter / min(p.area, q.area) > 0.8:
                ok = False
                break
        if ok:
            d["_poly"] = p
            keep.append(d)
    for k in keep:
        k.pop("_poly", None)
    return keep


# ----------------------------------------------------------------------------- 4c. furniture & fixtures
# height (m), category, which side goes against a wall ("short" = head/tank end, "long" = back, None = free)
FURN_SPEC = {
    "bed": (0.55, "furniture", "short"), "sofa": (0.80, "furniture", "long"), "chair": (0.85, "furniture", None),
    "table": (0.75, "furniture", None), "bedside_cupboard": (0.55, "furniture", "long"),
    "tv_cabinet": (0.50, "furniture", "long"), "half_height_cabinet": (0.90, "furniture", "long"),
    "high_cabinet": (2.10, "furniture", "long"), "wardrobe": (2.10, "furniture", "long"),
    "closet": (2.10, "furniture", "long"), "sauna_bench": (0.45, "furniture", "long"),
    "sink": (0.85, "plumbing", "long"), "bath": (0.55, "plumbing", "long"), "bath_tub": (0.55, "plumbing", "long"),
    "toilet": (0.75, "plumbing", "short"), "squat_toilet": (0.10, "plumbing", "short"), "urinal": (0.60, "plumbing", "short"),
    "gas_stove": (0.90, "appliance", "long"), "refrigerator": (1.80, "appliance", "long"),
    "washing_machine": (0.85, "appliance", "long"), "appliance": (0.90, "appliance", "long"),
    "fireplace": (1.00, "appliance", "long"), "chimney": (1.20, "appliance", None),
}
# floor-plan model icon classes -> furniture types (doors/windows/stairs are handled elsewhere)
ICON_FIXTURES = {3: "closet", 4: "appliance", 5: "toilet", 6: "sink", 7: "sauna_bench", 8: "fireplace",
                 9: "bath_tub", 10: "chimney"}
SAME_KIND = [{"toilet", "squat_toilet", "urinal"}, {"sink"}, {"bath", "bath_tub"},
             {"closet", "wardrobe", "high_cabinet", "half_height_cabinet"},
             {"appliance", "refrigerator", "washing_machine", "gas_stove"}, {"fireplace", "chimney"}]


def _kind(t):
    for k in SAME_KIND:
        if t in k:
            return frozenset(k)
    return frozenset([t])


def icon_fixtures(icon, T):
    """Fixtures the floor-plan model already segments -> rotated rectangles in px."""
    out = []
    for cls, name in ICON_FIXTURES.items():
        m = cv2.morphologyEx((icon == cls).astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((max(3, int(0.6 * T)),) * 2, np.uint8))     # join fragments of one object
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < max(12, 0.5 * T * T):
                continue
            ys, xs = np.nonzero(lab == i)
            rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            out.append({"type": name, "conf": 1.0, "corners": cv2.boxPoints(rect), "source": "floor-plan model"})
    return out


WET_ONLY = {"bath", "bath_tub", "toilet", "squat_toilet", "urinal"}
# floor-plan model room classes: 1 Outdoor, 3 Kitchen, 4 LivingRoom, 5 Bedroom, 6 Bath, 7 Entry/Hallway,
# 9 Storage, 10 Garage, 11 OtherRoom
DRY_ROOMS = {1, 3, 4, 5, 7, 10}                 # a bath / toilet can never be here
FITS_ROOM = {                                   # where a weak detection is believable
    "bed": {5, 11}, "bedside_cupboard": {5, 11}, "wardrobe": {5, 9, 11}, "high_cabinet": {3, 5, 9, 11},
    "half_height_cabinet": {3, 4, 9, 11}, "sofa": {4, 11}, "tv_cabinet": {4, 5, 11}, "chair": {3, 4, 5, 11},
    "table": {3, 4, 11}, "gas_stove": {3}, "refrigerator": {3, 9, 11}, "washing_machine": {6, 9, 11},
    "sink": {3, 6, 9, 11}, "bath": {6, 11}, "bath_tub": {6, 11}, "toilet": {6, 11}, "squat_toilet": {6, 11},
    "urinal": {6, 11}}


def _room_at(room, it, r):
    H, W = room.shape
    cx, cy = np.asarray(it["corners"], float).mean(0)
    x, y = int(np.clip(round(cx), 0, W - 1)), int(np.clip(round(cy), 0, H - 1))
    win = room[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].ravel()
    win = win[(win != 0) & (win != 2)]                       # ignore background / wall pixels
    indoor = win[win != 1]
    if indoor.size:                                          # pixels across an exterior wall are outdoors:
        return int(np.bincount(indoor, minlength=12).argmax())   # prefer the room the object is in
    return 1 if win.size else None


def filter_by_room(items, room, T):
    """Cross-check furniture with the floor-plan model's rooms.
    - a bath / toilet in a clearly dry room (hall, living, bedroom, kitchen, garage, outdoors) is a
      look-alike symbol (skylight, shaft) -> dropped
    - a weak detector hit (below FURNITURE_CONF) is kept only when the room fits (bed in a bedroom ...)"""
    keep, dropped = [], 0
    r = max(2, int(2 * T))
    for it in items:
        rc = _room_at(room, it, r)
        if it["type"] in WET_ONLY and rc in DRY_ROOMS:
            dropped += 1
            continue
        if it["source"] == "furniture detector" and it["conf"] < FURNITURE_CONF:
            if rc is None or rc not in FITS_ROOM.get(it["type"], set()):
                dropped += 1
                continue
        keep.append(it)
    return keep, dropped


_YOLO = {}


def detector_furniture(img, mpp, roi=None):
    """Run the furniture detector from your HF repo (skipped if it is not trained yet)."""
    if not FURNITURE_REPO:
        return []
    onnx = use_onnx()
    wfile = "checkpoints/best.onnx" if onnx else "checkpoints/best.pt"
    try:
        _, fp = model_files(FURNITURE_REPO, [wfile, "furniture_meta.json"])
        w = fp[wfile]
        meta = json.load(open(fp["furniture_meta.json"]))
    except Exception as e:
        print("furniture detector not available yet ({}): using fixtures from the floor-plan model only".format(
            type(e).__name__))
        return []
    if onnx:
        if _YOLO.get("w") != w:
            _YOLO.update(w=w, net=_onnx_session(w))
        dets = detect_furniture(_YOLO["net"], img, plan_px_per_m=1.0 / mpp, train_px_per_m=meta.get("train_px_per_m"),
                                conf=FURNITURE_LOW_CONF, zooms=FURNITURE_ZOOMS, roi=roi)
        return _split_doors(dets)
    if not os.environ.get("P3D_NO_INSTALL"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.3.253"], check=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/yolo")
    from ultralytics import YOLO, settings as _ysettings
    try:                                           # never write into the app folder (read-only for the app user)
        _ysettings.update({"runs_dir": os.path.join(os.environ.get("YOLO_CONFIG_DIR", "/tmp/yolo"), "runs")})
    except Exception:
        pass
    if _YOLO.get("w") != w:                       # load once, reload only when a new release arrives
        _YOLO.update(w=w, net=YOLO(w))
    dets = detect_furniture(_YOLO["net"], img, plan_px_per_m=1.0 / mpp, train_px_per_m=meta.get("train_px_per_m"),
                            conf=FURNITURE_LOW_CONF, zooms=FURNITURE_ZOOMS, roi=roi)   # weak hits are checked against the rooms later
    return _split_doors(dets)


def _split_doors(dets):
    """Detector hits -> furniture items (returned) and door-kind hits (kept for assign_door_types)."""
    _YOLO["doors"] = [{"type": d["cls"], "conf": round(d["conf"], 3), "corners": d["corners"]}
                      for d in dets if d["cls"] in DOOR_TYPES]
    return [{"type": d["cls"], "conf": round(d["conf"], 3), "corners": d["corners"], "source": "furniture detector"}
            for d in dets if d["cls"] in FURN_SPEC]


DOOR_TYPE_CONF = 0.4


def assign_door_types(plan):
    """Each door opening the floor-plan model found takes the kind of the detector's door symbol drawn on it
    (the symbol box touches the opening). No symbol box on a door -> its kind stays unknown: nothing guessed.
    Returns {kind: count}."""
    from shapely.geometry import Polygon, LineString
    dets = _YOLO.get("doors") or []
    if not dets:
        return {}                                   # detector without door kinds (or none drawn): say nothing
    mx, my = make_mapper(plan["mapping"], "x"), make_mapper(plan["mapping"], "y")
    boxes = []
    for d in dets:
        if d["conf"] < DOOR_TYPE_CONF:
            continue
        poly = Polygon([[float(mx(x)), float(my(y))] for x, y in d["corners"]]).buffer(0)
        if poly.area > 0.05:
            boxes.append((poly, d))
    walls = {w["id"]: w for w in plan["walls"]}
    counts = {}
    for o in plan["openings"]:
        if o["type"] != "door":
            continue
        w = walls.get(o["wall"])
        if w is None:
            continue
        a, d_, _, _ = wall_frame(w)
        c = np.array(o["center"], float)
        seg = LineString([c - d_ * o["width"] / 2, c + d_ * o["width"] / 2])
        best = None
        for poly, det in boxes:
            if poly.distance(seg) > 0.15:
                continue
            # the symbol spans the opening: most of the opening lies along the box
            cover = poly.buffer(0.15).intersection(seg).length / max(seg.length, 1e-6)
            if cover < 0.6:
                continue
            if best is None or det["conf"] > best["conf"]:
                best = det
        kind = best["type"] if best else "unknown"
        if best:
            o["door_type"], o["door_type_conf"] = best["type"], best["conf"]
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def build_furniture(items_px, plan):
    """Rotated px rectangles -> metres, with the back placed against the nearest wall."""
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union
    mx, my = make_mapper(plan["mapping"], "x"), make_mapper(plan["mapping"], "y")
    walls = []
    for w in plan["walls"]:
        a, d, n, L = wall_frame(w)
        h = w["thickness"] / 2
        walls.append(Polygon([a - n * h, a + d * L - n * h, a + d * L + n * h, a + n * h]))
    wall_union = unary_union(walls) if walls else None
    # detector first (exact rotation), then model fixtures that do not duplicate a detected object
    items_px = sorted(items_px, key=lambda d: (d["source"] != "furniture detector", -d["conf"]))
    out, polys = [], []
    for it in items_px:
        c = np.array([[float(mx(x)), float(my(y))] for x, y in it["corners"]])
        poly = Polygon(c).buffer(0)
        if poly.area < 0.04:
            continue
        if (it["type"] in WET_ONLY and it["source"] == "furniture detector" and wall_union is not None
                and wall_union.distance(poly) > 0.3):
            continue          # baths / toilets stand against a wall; free-floating X-boxes are skylights
        dup = False
        for q, o in zip(polys, out):
            inter = poly.intersection(q).area
            if inter / min(poly.area, q.area) > 0.5 and _kind(it["type"]) == _kind(o["type"]):
                dup = True
                break
        if dup:
            continue
        e01, e12 = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
        if e01 >= e12:
            long_dir, width, depth = (c[1] - c[0]) / e01, e01, e12
        else:
            long_dir, width, depth = (c[2] - c[1]) / e12, e12, e01
        centre = c.mean(0)
        # furniture sits square to the walls: snap the rotation to the wall grid when it is close
        ang = np.degrees(np.arctan2(long_dir[1], long_dir[0])) % 90
        tol = 25 if it["source"] == "floor-plan model" else 12      # model blobs give rough angles
        if min(ang, 90 - ang) <= tol:
            k = np.round(np.degrees(np.arctan2(long_dir[1], long_dir[0])) / 90.0) * 90.0
            long_dir = np.array([np.cos(np.radians(k)), np.sin(np.radians(k))])
            if it["source"] == "floor-plan model":
                # rough blob: measure the real extent along the snapped axes
                sd = np.array([-long_dir[1], long_dir[0]])
                width = float(np.ptp(c @ long_dir)); depth = float(np.ptp(c @ sd))
                if depth > width:
                    long_dir, width, depth = sd, depth, width
            short = np.array([-long_dir[1], long_dir[0]])
            c = np.array([centre + sa * long_dir * width / 2 + sb * short * depth / 2
                          for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        # real size settles look-alike symbols (seats in particular)
        if it["type"] == "chair" and width >= 1.1:
            it = dict(it, type="sofa")
        elif it["type"] == "sofa" and width < 0.9:
            it = dict(it, type="chair")
        height, cat, back = FURN_SPEC.get(it["type"], (0.8, "furniture", None))
        short_dir = np.array([-long_dir[1], long_dir[0]])
        front = short_dir
        if back and wall_union is not None:
            if back == "short":   # head / tank end against the wall -> faces along the long axis
                cands = [(centre + long_dir * width / 2, -long_dir), (centre - long_dir * width / 2, long_dir)]
            else:                 # back of the unit against the wall -> faces across
                cands = [(centre + short_dir * depth / 2, -short_dir), (centre - short_dir * depth / 2, short_dir)]
            front = min(cands, key=lambda pc: wall_union.distance(Point(pc[0])))[1]
        out.append({"id": len(out), "type": it["type"], "category": cat, "source": it["source"],
                    "confidence": it["conf"], "center": [round(float(v), 4) for v in centre],
                    "width": round(float(width), 3), "depth": round(float(depth), 3), "height": height,
                    "front": [round(float(v), 4) for v in front],
                    "rotation_deg": round(float(np.degrees(np.arctan2(front[1], front[0]))), 2),
                    "corners": [[round(float(x), 4), round(float(y), 4)] for x, y in c]})
        polys.append(poly)
    return out


FURN_COLORS = {"furniture": [176, 132, 92, 255], "plumbing": [240, 242, 246, 255], "appliance": [150, 155, 162, 255]}


def furniture_meshes(furniture):
    import trimesh
    parts = {}
    for f in furniture:
        v, fc = prism(f["corners"], 0.0, f["height"])
        parts.setdefault(f["category"], []).append(trimesh.Trimesh(v, fc, process=False))
    meshes = {}
    for cat, ms in parts.items():
        m = trimesh.util.concatenate(ms)
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile(FURN_COLORS[cat], (len(m.faces), 1)))
        meshes[cat] = m
    return meshes


import re
# ----------------------------------------------------------------------------- 3b. stairs, entrance steps, stepped areas
# Every stair gets: kind (entrance / interior / terrace), shape (straight / flared / irregular), the number of
# risers, riser height, tread depth, width, run, base and top level, and one solid block per tread.
# Each value says where it came from, best source first:
#   written on the plan (dimension, "12R @ 150", "+0.45 PLINTH")  >  counted from the drawn tread lines
#   >  your setting (PLINTH_HEIGHT)  >  standard assumption (flagged in "warnings")
_N_RISERS = re.compile(r"\b(\d{1,2})\s*(?:NOS?\.?\s*)?(?:R|RISERS?)\b", re.I)
_N_STEPS = re.compile(r"\b(\d{1,2})\s*(?:NOS?\.?\s*)?(?:STEPS?|TREADS?)\b", re.I)
_TREAD_MM = re.compile(r"\bT(?:READ|D)?\s*[@=:]?\s*(\d{3})\b", re.I)
_RISER_MM = re.compile(r"(?:\bR(?:ISER)?\s*[@=:]?\s*|@\s*)(\d{2,3})\b", re.I)
_LEVEL = re.compile(r"(?:^|[\s(])\+\s*(\d+(?:\.\d+)?)")
_LEVEL_WORDS = re.compile(r"PLINTH|\bP\.?L\b|F\.?F\.?L|FLOOR\s*LEVEL|LVL", re.I)


def _raw(t):
    return t.get("raw") or t.get("text") or ""


def _plinth_from_levels(toks):
    """'+0.45', '+450', 'PLINTH LVL +0.60' -> plinth height in metres (or None)."""
    cands = []
    for t in toks:
        raw = _raw(t)
        for m in _LEVEL.finditer(" " + raw):
            v = float(m.group(1))
            v = v if v <= 3 else v / 1000.0
            if 0.05 <= v <= 2.0:
                cands.append((bool(_LEVEL_WORDS.search(raw)), v))
    if not cands:
        return None
    worded = [v for w, v in cands if w]
    return float(np.median(worded or [v for _, v in cands]))


def _stair_notes(toks, cx, cy, r_px, box=None):
    """Notes written next to a stair: riser count, riser height, UP / DN labels.
    box = (x0, y0, x1, y1) of the stair: distance is measured to its outline, not its centre, so a long note
    ("16R @ 150, T 300") written beside or across the flight counts even when its centre is further away."""
    def dist(t):
        if box is None:
            return np.hypot(t["x"] - cx, t["y"] - cy)
        dx = max(box[0] - t["x"], 0.0, t["x"] - box[2])
        dy = max(box[1] - t["y"], 0.0, t["y"] - box[3])
        return np.hypot(dx, dy)
    near = [t for t in toks if dist(t) <= r_px]
    text = " ".join(dict.fromkeys(_raw(t) for t in near))
    out = {}
    m = _N_RISERS.search(text) or _N_STEPS.search(text)
    if m and 2 <= int(m.group(1)) <= 40:
        out["risers"] = int(m.group(1))
    for m in _RISER_MM.finditer(text):
        if 100 <= int(m.group(1)) <= 220:
            out["riser"] = int(m.group(1)) / 1000.0
    for m in _TREAD_MM.finditer(text):
        if 200 <= int(m.group(1)) <= 400:
            out["tread"] = int(m.group(1)) / 1000.0
    out["up"] = [(t["x"], t["y"]) for t in near if _raw(t).strip().upper().rstrip(".") == "UP"]
    out["dn"] = [(t["x"], t["y"]) for t in near if _raw(t).strip().upper().rstrip(".") in ("DN", "DOWN")]
    return out


def _zoom_labels(original, s, x0, y0, x1, y1):
    """Short words like UP / DN are easy to miss on the whole sheet: re-read the area around a stair, zoomed."""
    X0, Y0, X1, Y1 = int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s)
    crop = original[Y0:Y1, X0:X1]
    if crop.size == 0:
        return {}
    z = 2.0 if max(crop.shape[:2]) < 1500 else 1.0
    big = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) if z != 1 else crop
    if big.ndim == 2:
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    out = {"up": [], "dn": []}
    for t in ocr_tokens(big, "local"):
        w = _raw(t).strip().upper().rstrip(".")
        pt = ((t["x"] / z + X0) / s, (t["y"] / z + Y0) / s)
        if w == "UP":
            out["up"].append(pt)
        elif w in ("DN", "DOWN"):
            out["dn"].append(pt)
    return out


def _written_length(toks, cx, cy, r_px, measured, tol=0.12):
    """A written dimension near the stair that matches a measured length (m) -> (value, text) or None."""
    best = None
    for t in toks:
        if t["kind"] != "num" or np.hypot(t["x"] - cx, t["y"] - cy) > r_px:
            continue
        for v in (t["value"], t["value"] / 100.0, t["value"] / 1000.0):
            if v > 0 and abs(v - measured) / measured <= tol:
                err = abs(v - measured) / measured
                if best is None or err < best[2]:
                    best = (v, _raw(t), err)
    return None if best is None else best[:2]


def _window(shape, x0, y0, x1, y1, pad):
    H, W = shape
    return max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)


def _count_treads(comp, box, D_model, original, s, m_per_opx):
    """Count treads between the drawn lines inside the stair (full-resolution drawing).
    comp: bool crop of the stair (model px) at box=(ox, oy); D_model: distance to the HIGH side, same crop.
    Returns (n, label image low->high 1..n, (X0, Y0)) in original px, or None."""
    ox, oy = box
    H, W = comp.shape
    X0, Y0 = int(ox * s), int(oy * s)
    X1, Y1 = min(original.shape[1], int(np.ceil((ox + W) * s))), min(original.shape[0], int(np.ceil((oy + H) * s)))
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return None
    crop = original[Y0:Y1, X0:X1]
    size = (X1 - X0, Y1 - Y0)
    region = cv2.resize(comp.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    D = cv2.resize(D_model.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    ink = (gray < float(np.clip(thr, 100, 200))).astype(np.uint8)   # Otsu can collapse on near-white crops
    ink = cv2.dilate(ink, np.ones((2, 2), np.uint8)) > 0              # close tiny breaks in tread lines
    free = region & ~ink
    n, lab, st, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    min_area = max(20, 0.02 / m_per_opx ** 2)                         # smaller than a 0.2 x 0.1 m tread = noise
    comps = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_area:
            continue
        d = D[lab == i]
        comps.append((float(np.median(d)), float(np.percentile(d, 20)), float(np.percentile(d, 80)), i))
    if len(comps) < 2:
        return None
    # a strip along the side (inside the model's stair area, outside the drawn stair) joins many treads:
    # far too long in the climbing direction to be one tread -> not a tread
    spans = np.array([c[2] - c[1] for c in comps])
    typical = float(np.median(spans))
    comps = [c for c, sp in zip(comps, spans) if sp <= 2.5 * max(typical, 1.0)]
    if len(comps) < 2:
        return None
    comps.sort()
    # pieces of one tread split by the walking line / arrow sit at the same distance from the top -> one tread
    groups = [[comps[0]]]
    for c in comps[1:]:
        g = groups[-1]
        lo, hi = min(x[1] for x in g), max(x[2] for x in g)
        ov = min(hi, c[2]) - max(lo, c[1])
        if ov > 0.5 * min(hi - lo, c[2] - c[1]) + 1e-6:
            g.append(c)
        else:
            groups.append([c])
    k = len(groups)
    # count by pitch over the whole run, so treads merged or lost in the middle do not shrink the count
    if k >= 3:
        cen = np.array([np.median([c[0] for c in g]) for g in groups])
        pitch = float(np.median(np.diff(cen)))
        dr = D[region]
        span = float(np.percentile(dr, 99) - np.percentile(dr, 1)) if dr.size else 0.0
        if pitch > 0:
            k_pitch = int(round(span / pitch))
            if k_pitch > k:
                k_full = k_pitch
            else:
                k_full = k
        else:
            k_full = k
    else:
        k_full = k
    covered = sum(st[c[3], cv2.CC_STAT_AREA] for g in groups for c in g)
    if not (2 <= k_full <= 40) or covered < 0.25 * region.sum():
        return None
    out = np.zeros(lab.shape, np.int32)
    for j, g in enumerate(groups):                                   # groups: high (near anchor) -> low
        for c in g:
            out[lab == c[3]] = k - j                                 # label 1 = lowest step
    # give the line pixels to the nearest tread so the treads tile the stair
    _, idx = ndimage.distance_transform_edt(out == 0, return_indices=True)
    filled = out[idx[0], idx[1]]
    filled[~(region | (out > 0))] = 0
    return k_full, filled, (X0, Y0)


def _label_polys(labels, X0, Y0, s, mx, my, m_per_opx):
    """Tread label image (original px) -> list of shapely polygons in metres, index 0 = lowest."""
    from shapely.geometry import Polygon
    polys = []
    eps = max(1.0, 0.03 / m_per_opx)
    for k in range(1, labels.max() + 1):
        cs, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            polys.append(None)
            continue
        c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), eps, True)[:, 0]
        if len(c) < 3:
            polys.append(None)
            continue
        p = Polygon([(float(mx((x + X0) / s)), float(my((y + Y0) / s))) for x, y in c]).buffer(0)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        polys.append(p if p.area > 0.01 else None)
    return polys


def _slice(poly, centre, d, L, k):
    """Cut a stair outline into k equal treads along the run direction d (low -> high)."""
    from shapely.geometry import Polygon
    nrm = np.array([-d[1], d[0]])
    big = 100.0
    out = []
    for i in range(k):
        u0, u1 = -L / 2 + L * i / k, -L / 2 + L * (i + 1) / k
        band = Polygon([centre + d * u0 - nrm * big, centre + d * u1 - nrm * big,
                        centre + d * u1 + nrm * big, centre + d * u0 + nrm * big])
        p = poly.intersection(band)
        if p.geom_type != "Polygon":
            ps = [g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"]
            p = max(ps, key=lambda g: g.area) if ps else None
        out.append(p if p is not None and p.area > 1e-4 else None)
    return out


def _poly_list(p):
    return [[round(float(x), 4), round(float(y), 4)] for x, y in list(p.exterior.coords)[:-1]]


def _chain_flights(infos):
    """Interior flights that touch each other (a split / dog-leg stair: main flight -> landing -> flights)
    share one storey height: the longest flight goes from the floor to the landing, the others from the
    landing up. Each flight is turned so it climbs away from the one below."""
    inter = [i for i in infos if i["kind"] == "interior"]
    seen = set()
    for a in range(len(inter)):
        if a in seen:
            continue
        group, todo = [], [a]
        while todo:
            k = todo.pop()
            if k in seen:
                continue
            seen.add(k)
            group.append(k)
            todo += [j for j in range(len(inter)) if j not in seen and inter[k]["hull"].distance(inter[j]["hull"]) < 0.4]
        if len(group) < 2:
            continue
        fl = [inter[k] for k in group]
        for f_ in fl:                                     # unknown counts: from the run (about 280 mm treads)
            if not f_["n"]:
                f_["n"] = max(2, int(round(f_["run"] / 0.28)) + 1)
                f_["sources"]["risers"] = "estimated from the run length"
                f_["warnings"].append("risers not written or readable: estimated from the run")
        main = max(fl, key=lambda f_: f_["run"])
        uppers = [f_ for f_ in fl if f_ is not main]
        ucentre = np.mean([u["centre"] for u in uppers], 0)
        ends = lambda f_: (f_["centre"] - f_["d"] * f_["run"] / 2, f_["centre"] + f_["d"] * f_["run"] / 2)
        lo, hi = ends(main)
        if np.linalg.norm(lo - ucentre) < np.linalg.norm(hi - ucentre):  # main climbs towards the landing
            main["d"] = -main["d"]
        main["direction"] = "towards the landing and the upper flights"
        top_main = main["centre"] + main["d"] * main["run"] / 2
        for u in uppers:
            # an upper flight climbs AWAY from the landing: on a split stair the wings turn sideways,
            # left one to the left, right one to the right
            off = u["centre"] - top_main
            nrm = np.array([-u["d"][1], u["d"][0]])
            if abs(np.dot(nrm, off)) > abs(np.dot(u["d"], off)) and len(uppers) > 1:
                u["d"] = nrm                               # the flight runs across what was taken as its width
                u["run"], u["width"] = u["width"], u["run"]
                u["width_low"] = u["width_high"] = u["width"]
            if np.dot(u["d"], off) < 0:
                u["d"] = -u["d"]                          # upper flights start at the landing
            u["direction"] = "from the landing up, away from the main flight"
        n_up = max(u["n"] for u in uppers)                # parallel flights (split stair) climb together
        r = WALL_HEIGHT / (main["n"] + n_up)
        # a riser height written on the plan ("16R @ 150") is exact: the main flight climbs n x riser, the
        # flights above the landing take what is left of the storey at the same riser height
        r_w = next((f_["notes"]["riser"] for f_ in [main] + uppers if f_["notes"].get("riser")), None)
        if r_w and main["notes"].get("risers") and WALL_HEIGHT - main["n"] * r_w > 0.5 * r_w:
            low = main["n"] * r_w
            n_up = max(1, int(round((WALL_HEIGHT - low) / r_w)))
            main.update(chain_base=0.0, chain_total=low, chain_size=len(fl), chain_rsrc="written: {} risers x {:.0f} mm "
                        "to the landing".format(main["n"], r_w * 1000))
            for u in uppers:
                u.update(chain_base=low, chain_total=WALL_HEIGHT - low, chain_size=len(fl),
                         chain_rsrc="rest of the storey height above the landing at the written {:.0f} mm "
                         "risers".format(r_w * 1000))
                u["n"] = n_up
                u["sources"]["risers"] = "storey height left above the landing / written riser height"
                u["warnings"] = [w_ for w_ in u["warnings"] if not w_.startswith("risers not written")]
                if abs((WALL_HEIGHT - low) / n_up - r_w) > 0.01:
                    u["warnings"].append("the storey height ({:.2f} m) does not divide into {:.0f} mm risers above "
                                         "the landing: check".format(WALL_HEIGHT, r_w * 1000))
        else:
            main.update(chain_base=0.0, chain_total=r * main["n"], chain_size=len(fl))
            for u in uppers:
                u.update(chain_base=r * main["n"], chain_total=WALL_HEIGHT - r * main["n"], chain_size=len(fl))
                u["n"] = n_up
        for f_ in fl:
            f_["warnings"] = [w_ for w_ in f_["warnings"] if not w_.startswith("direction not marked")]


def _closed_box(run, d, n, ink, thick, Tk):
    """Furniture symbols (sofas, beds, tables) are nested rectangles: their parallel lines are tied together
    at both ends by short cross lines. Step lines are not - they stop at an open edge, a wall or a stringer on
    at most one side. Look along both end edges of the group (wall ink excluded): drawn on both -> a box."""
    H, W = ink.shape
    free = ink & (1 - cv2.dilate(thick, np.ones((5, 5), np.uint8)))
    offs = [q[0] for q in run]
    o0, o1 = min(offs), max(offs)
    if o1 - o0 < 1:
        return False
    cover = []
    for u in (float(np.median([q[1] for q in run])), float(np.median([q[2] for q in run]))):
        hits, tot = 0, 0
        for o in np.linspace(o0, o1, max(8, int(o1 - o0))):
            best = 0
            for du in (-2, -1, 0, 1, 2):                       # the cross line may sit a pixel or two off
                x, y = (d * (u + du) + n * o).round().astype(int)
                if 0 <= x < W and 0 <= y < H and free[y, x]:
                    best = 1
                    break
            hits += best
            tot += 1
        cover.append(hits / max(tot, 1))
    width = float(np.median([q[2] - q[1] for q in run]))
    spacing = (o1 - o0) / max(len(run) - 1, 1)
    # a flight is wide for its tread spacing (a 1 m stair with 280 mm treads is already ~3.5x);
    # a furniture symbol is a small box: both ends drawn AND narrow
    return min(cover) >= 0.3 and width < 3.0 * spacing


def drawn_step_regions(original, shape, have_px, wall_px, T):
    """Steps the model did not mark, read from the drawing: 4+ parallel thin lines, evenly spaced about a tread
    apart, overlapping each other (stepped seating, sunken areas, unmarked flights).
    Returns stair entries like vectorise() makes, in model px."""
    if original is None:
        return []
    g = original if original.ndim == 2 else cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    k = g.shape[1] / shape[1]                                  # drawing px per model px
    ink = (g < 140).astype(np.uint8)
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    thin = (ink & (1 - cv2.dilate(thick, np.ones((3, 3), np.uint8)))) * 255
    segs = cv2.HoughLinesP(thin, 1, np.pi / 360, 25, minLineLength=int(max(20, 2.5 * T * k)), maxLineGap=3)
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(float)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    out, used = [], np.zeros(len(segs), bool)
    model_px = have_px.copy()                                 # stairs the model marked
    found_px = np.zeros(shape, bool)                          # stepped areas found here
    for a0 in np.unique(np.round(ang / 3) * 3):
        idx = np.where((np.abs(((ang - a0) + 90) % 180 - 90) <= 3) & ~used)[0]
        if len(idx) < 4:
            continue
        d = np.array([np.cos(np.radians(a0)), np.sin(np.radians(a0))])
        n = np.array([-d[1], d[0]])
        # one entry per drawn line: merge Hough duplicates (same offset, overlapping)
        lines_ = []
        for i in sorted(idx, key=lambda i: (segs[i, :2] @ n)):
            off = float(((segs[i, :2] + segs[i, 2:]) / 2) @ n)
            u0, u1 = sorted([float(segs[i, :2] @ d), float(segs[i, 2:] @ d)])
            for L_ in lines_:
                if abs(L_[0] - off) <= 2.5 and min(L_[2], u1) - max(L_[1], u0) > -3:
                    L_[1], L_[2] = min(L_[1], u0), max(L_[2], u1)
                    break
            else:
                lines_.append([off, u0, u1])
        lines_.sort()
        lo_s, hi_s = 0.6 * T * k, 2.6 * T * k
        i = 0
        while i < len(lines_) - 3:
            run = [lines_[i]]
            for L_ in lines_[i + 1:]:
                gap = L_[0] - run[-1][0]
                ov = min(L_[2], run[-1][2]) - max(L_[1], run[-1][1])
                if gap < lo_s * 0.5:
                    continue                                    # a double line, not the next tread
                ok_ov = ov >= 0.5 * min(L_[2] - L_[1], run[-1][2] - run[-1][1])
                med_len = float(np.median([q[2] - q[1] for q in run]))
                ok_ov = ok_ov and 0.4 * med_len <= (L_[2] - L_[1]) <= 2.5 * med_len   # tread lines, not dimensions
                if len(run) >= 2:
                    med = float(np.median(np.diff([q[0] for q in run])))
                    one = abs(gap - med) <= 0.35 * med
                    two = abs(gap - 2 * med) <= 0.35 * med       # the line finder missed one tread line
                    if ok_ov and (one or two):
                        run.append(L_)
                        continue
                    if gap > 2.5 * med:
                        break
                    continue
                if lo_s <= gap <= hi_s and ok_ov:
                    run.append(L_)
                elif gap > hi_s:
                    break
            if len(run) >= 4 and _closed_box(run, d, n, ink, thick, k * T):
                print("  drawn lines rejected as steps: they close into boxes (furniture), not open treads")
                i += len(run)
                continue
            if len(run) >= 4:
                pts = []
                for off, u0, u1 in run:
                    pts += [d * u0 + n * off, d * u1 + n * off]
                hull = cv2.convexHull(np.array(pts, np.float32) / k)[:, 0]
                m = np.zeros(shape, np.uint8)
                cv2.fillPoly(m, [np.round(hull).astype(np.int32)], 1)
                m = m > 0
                area = m.sum()
                # skip what the model already marked, and duplicates of an arm already found (the other arm
                # of an L overlaps it only at the corner)
                if area and (m & model_px).sum() < 0.3 * area and (m & found_px).sum() < 0.8 * area \
                        and (m & wall_px).sum() < 0.25 * area:
                    ys, xs = np.nonzero(m)
                    x0, y0 = xs.min(), ys.min()
                    out.append({"x0": float(x0), "y0": float(y0), "x1": float(xs.max() + 1), "y1": float(ys.max() + 1),
                                "ox": int(x0), "oy": int(y0), "mask": m[y0:ys.max() + 1, x0:xs.max() + 1].copy(),
                                "drawn": True, "n_lines": len(run), "line_dir": (float(d[0]), float(d[1]))})
                    found_px = found_px | m
                i += len(run)
            else:
                i += 1
    return out


def _believable_drawn_steps(st, toks, mpp, pad):
    """Steps found only in the drawing must look like a place people walk: at least 1.2 m wide,
    unless the drawing says so itself (an UP / DN label or a level mark next to them).
    Furniture symbols (a sofa is ~1 m) fail this."""
    ys, xs = np.nonzero(st["mask"])
    d = np.array(st.get("line_dir", (1.0, 0.0)))
    pts = np.column_stack([xs + st["ox"], ys + st["oy"]]).astype(float)
    width_m = float(np.ptp(pts @ d)) * mpp
    cx, cy = pts.mean(0)
    evidence = False
    for t in toks or []:
        if abs(t["x"] - cx) > pad + 0.5 * np.ptp(pts[:, 0]) or abs(t["y"] - cy) > pad + 0.5 * np.ptp(pts[:, 1]):
            continue
        w = _raw(t).strip().upper().rstrip(".")
        if w in ("UP", "DN", "DOWN") or re.match(r"^[+\-±]\s*\d+[.,]\d+", w):
            evidence = True
            break
    if width_m < 1.2 and not evidence:
        print("  drawn lines rejected as steps: only {:.2f} m wide and nothing on the plan says they are steps "
              "(furniture?)".format(width_m))
        return False
    return True


def build_stairs(v, toks, room, plan, original=None):
    """Detected stair regions -> exact stairs, entrance steps and stepped areas (plan.json 'stairs' + 'levels')."""
    from shapely.geometry import Point, Polygon
    mx, my = make_mapper(plan["mapping"], "x"), make_mapper(plan["mapping"], "y")
    MX, MY = (lambda q: float(mx(q))), (lambda q: float(my(q)))
    mpp = float(plan["mapping"]["scale_m_per_px"])
    s = (original.shape[1] / room.shape[1]) if original is not None else None
    m_per_opx = mpp / s if s else None
    footprint = Polygon(plan["floor"]["polygon"]).buffer(0) if plan.get("floor") else None
    T = v["T"]
    pad = int(max(3 * T, 1.5 / mpp))
    stair_px = np.zeros(room.shape, bool)
    for st in v["stairs"]:
        if "mask" in st:
            stair_px[st["oy"]:st["oy"] + st["mask"].shape[0], st["ox"]:st["ox"] + st["mask"].shape[1]] |= st["mask"]
    walls_px = room == WALL
    extra = []
    if "drawn_steps" in ASSIST:
        extra = drawn_step_regions(original, room.shape, stair_px, walls_px, v["T"])
        extra = [st for st in extra if _believable_drawn_steps(st, toks, mpp, pad)]
    if extra:
        print("  steps read from the drawing (not marked by the model): {} areas".format(len(extra)))
        for st in extra:
            stair_px[st["oy"]:st["oy"] + st["mask"].shape[0], st["ox"]:st["ox"] + st["mask"].shape[1]] |= st["mask"]
    all_st = list(v["stairs"]) + extra
    indoor = ~np.isin(room, (0, 1)) & (room != WALL) & ~stair_px
    # open ground INSIDE the building, as the model marks it (background / outdoor within the outline): a sandpit,
    # sunken court, amphitheatre floor. Steps beside it go down into it - the model decides, nothing is guessed.
    open_inside, oi_lab = None, None
    if footprint is not None and not footprint.is_empty:
        from shapely import contains_xy
        op = np.isin(room, (0, 1)) & ~walls_px & ~stair_px
        ys_o, xs_o = np.nonzero(op)
        if len(xs_o):
            inside = contains_xy(footprint.buffer(-0.05), mx(xs_o.astype(float)), my(ys_o.astype(float)))
            open_inside = np.zeros(room.shape, np.uint8)
            open_inside[ys_o[inside], xs_o[inside]] = 1
            n_oi, oi_lab, oi_st, _ = cv2.connectedComponentsWithStats(open_inside)
            min_px = 1.0 / (mpp * mpp)                                # under 1 m2: a speck, not a pit
            Ho, Wo = room.shape
            pit_word = re.compile(r"PIT|SUNKEN|COURT|AMPHI", re.I)

            def _regions_at(t):
                """Open-ground regions a text belongs to: the one under it, or the ones continuing the region of
                room class the model put under the text."""
                x_, y_ = int(round(t["x"])), int(round(t["y"]))
                if not (0 <= y_ < Ho and 0 <= x_ < Wo):
                    return set()
                if oi_lab[y_, x_]:
                    return {int(oi_lab[y_, x_])}
                c_ = room[y_, x_]
                if c_ in (0, 1, WALL):
                    return set()
                same = ((room == c_) & ~walls_px).astype(np.uint8)
                ff = np.zeros((Ho + 2, Wo + 2), np.uint8)
                cv2.floodFill(same, ff, (x_, y_), 2)
                patch = same == 2
                # the open ground continues the labelled room when they share at least ~1 m of open boundary
                # (no wall, no stair between): the model classified only part of that room's floor
                ring_ = (cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~patch
                labs_, cnt_ = np.unique(oi_lab[ring_], return_counts=True)
                return {int(q) for q, n_ in zip(labs_, cnt_) if q and n_ * mpp >= 1.0}

            at = [(t, _regions_at(t)) for t in toks if t["kind"] in ("size", "label")]
            for l_ in range(1, n_oi):
                small = oi_st[l_, cv2.CC_STAT_AREA] < min_px
                # a written room size inside it ("6000 x 6000"): a room the model left unclassified, its floor
                # stays - unless its name says it is a pit / sunken court
                room_named = any(t["kind"] == "size" and l_ in r for t, r in at) and not any(
                    t["kind"] == "label" and l_ in r and pit_word.search(t.get("text", "")) for t, r in at)
                if small or room_named:
                    if room_named and not small:
                        print("  open ground with a written room size in it kept as floor (an unlabelled room, "
                              "not a pit): {:.1f} m2".format(oi_st[l_, cv2.CC_STAT_AREA] * mpp * mpp))
                    open_inside[oi_lab == l_] = 0
                    oi_lab[oi_lab == l_] = 0
            open_inside = open_inside > 0

    infos = []
    for st in all_st:
        if "mask" not in st:
            continue
        comp, ox, oy = st["mask"], st["ox"], st["oy"]
        h, w = comp.shape
        ys, xs = np.nonzero(comp)
        pts = np.stack([xs + ox, ys + oy], 1).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        hull = cv2.convexHull(pts)[:, 0]
        area = float(comp.sum())
        rect_sol = area / max(rect[1][0] * rect[1][1], 1.0)
        hull_sol = area / max(cv2.contourArea(hull), 1.0)
        shape = "straight" if rect_sol >= 0.85 else ("flared" if hull_sol >= 0.9 else "irregular")
        # metres
        hull_m = Polygon([(MX(x), MY(y)) for x, y in hull]).buffer(0)
        box_m = np.array([[MX(x), MY(y)] for x, y in box])
        e01, e12 = np.linalg.norm(box_m[1] - box_m[0]), np.linalg.norm(box_m[2] - box_m[1])
        if e01 >= e12:
            run, width, d = e01, e12, (box_m[1] - box_m[0]) / max(e01, 1e-9)
        else:
            run, width, d = e12, e01, (box_m[2] - box_m[1]) / max(e12, 1e-9)
        centre = box_m.mean(0)
        if width < 0.6 or run < 0.5 or hull_m.area < 0.8:
            continue                                                # too small for a stair -> false positive
        # kind: outside the building = entrance steps; L / U shaped stepped area inside = terrace
        out_frac = float(np.isin(room[oy:oy + h, ox:ox + w][comp], (0, 1)).mean())
        # the building outline decides; the model's "outdoor" pixels only count right at the outline
        # (an open lobby the model does not label as a room is still inside the building)
        if footprint is not None:
            pc = Point(*centre)
            outside = (not footprint.contains(pc)) or (out_frac >= 0.6 and footprint.exterior.distance(pc) < 1.0)
        else:
            outside = out_frac >= 0.4
        # a stair the model marks is a stair: outside the building outline it leads up to the floor,
        # inside it leads to the next floor. Stepped areas (sunken / raised) only with the "stepped_areas" helper.
        stepped = "stepped_areas" in ASSIST and (shape == "irregular" or st.get("drawn"))
        kind = "entrance" if outside else ("terrace" if stepped else "interior")
        pit_lab = []
        if not outside and open_inside is not None:
            r_ = max(int(round(0.6 / mpp)), int(T), 3)
            Hr, Wr = room.shape
            y0r, y1r, x0r, x1r = max(oy - r_, 0), min(oy + h + r_, Hr), max(ox - r_, 0), min(ox + w + r_, Wr)
            cw = np.zeros((y1r - y0r, x1r - x0r), np.uint8)
            cw[oy - y0r:oy - y0r + h, ox - x0r:ox - x0r + w] = comp
            ring = (cv2.dilate(cw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2)) > 0) & (cw == 0)
            oi = open_inside[y0r:y1r, x0r:x1r]
            if ring.sum() and (oi & ring).sum() >= 0.15 * ring.sum():
                kind = "terrace"
                pit_lab = [int(l_) for l_ in np.unique(oi_lab[y0r:y1r, x0r:x1r][oi & ring]) if l_]
        # distance (model px) to the HIGH side of the stair
        wx0, wy0, wx1, wy1 = _window(room.shape, ox, oy, ox + w, oy + h, pad)
        cx_px, cy_px = float(xs.mean() + ox), float(ys.mean() + oy)
        notes = _stair_notes(toks, cx_px, cy_px, max(pad, 0.6 * max(h, w)), box=(ox, oy, ox + w, oy + h))
        warnings, direction = [], None
        ends_px = []                                                # the two run ends (model px)
        bx = np.array(box, float)
        if np.linalg.norm(bx[1] - bx[0]) >= np.linalg.norm(bx[2] - bx[1]):
            ends_px = [(bx[0] + bx[3]) / 2, (bx[1] + bx[2]) / 2]
        else:
            ends_px = [(bx[0] + bx[1]) / 2, (bx[2] + bx[3]) / 2]
        if kind == "entrance":
            anchor = indoor[wy0:wy1, wx0:wx1]
            direction = "rises towards the building"
        elif kind == "terrace" and pit_lab:
            anchor = indoor[wy0:wy1, wx0:wx1]                    # high side = the floor, low side = the open ground
            direction = "goes DOWN to the open area beside it (the model marks it as open ground)"
        elif kind == "terrace":
            anchor = walls_px[wy0:wy1, wx0:wx1]
            direction = "rises towards the walls (assumed for a stepped area)"
        else:
            anchor = None
        if anchor is not None and anchor.any():
            Dw = ndimage.distance_transform_edt(~anchor)
        else:
            if not (notes["up"] or notes["dn"]) and original is not None:
                notes.update({k: v_ for k, v_ in _zoom_labels(original, s, wx0, wy0, wx1, wy1).items() if v_})
            # interior: top = end away from the 'UP' label (UP is written at the foot), or at the 'DN' label
            top = 1
            if notes["up"]:
                u = np.array(notes["up"][0])
                top = int(np.argmax([np.linalg.norm(e - u) for e in ends_px]))
                direction = "from the UP label"
            elif notes["dn"]:
                u = np.array(notes["dn"][0])
                top = int(np.argmin([np.linalg.norm(e - u) for e in ends_px]))
                direction = "from the DN label"
            else:
                direction = "assumed (no UP / DN label)"
                warnings.append("direction not marked on the plan: check which end goes up")
            a = np.zeros((wy1 - wy0, wx1 - wx0), np.uint8)
            far = ends_px[top] + (ends_px[top] - ends_px[1 - top]) / max(np.linalg.norm(ends_px[top] - ends_px[1 - top]), 1e-9) * 2
            ax_ = (ends_px[top] - ends_px[1 - top]) / max(np.linalg.norm(ends_px[top] - ends_px[1 - top]), 1e-9)
            pn = np.array([-ax_[1], ax_[0]]) * (h + w)              # a line across the top end, not a point
            cv2.line(a, tuple(int(q) for q in (far + pn - [wx0, wy0])), tuple(int(q) for q in (far - pn - [wx0, wy0])), 1, 2)
            Dw = ndimage.distance_transform_edt(a == 0)
        D_crop = Dw[oy - wy0:oy - wy0 + h, ox - wx0:ox - wx0 + w]
        Dat = lambda e: Dw[int(np.clip(e[1] - wy0, 0, Dw.shape[0] - 1)), int(np.clip(e[0] - wx0, 0, Dw.shape[1] - 1))]
        if st.get("line_dir"):
            # read from the drawing: the steps climb across their lines
            ld = np.array(st["line_dir"]); nd = np.array([-ld[1], ld[0]])
            cpx = np.array([cx_px, cy_px])
            ext = 0.5 * max(h, w)
            ends_px = [cpx - nd * ext, cpx + nd * ext]
        elif kind != "interior":
            # the run is the axis that climbs: the pair of opposite edges with the biggest height difference
            # (entrance steps are often wider than deep, so the long side is not always the run)
            pairs = [[(bx[0] + bx[1]) / 2, (bx[2] + bx[3]) / 2], [(bx[1] + bx[2]) / 2, (bx[3] + bx[0]) / 2]]
            ends_px = max(pairs, key=lambda pr: abs(Dat(pr[0]) - Dat(pr[1])))
        # low -> high direction along the run
        lo_i = int(np.argmax([Dat(e) for e in ends_px]))
        lo_m = np.array([MX(ends_px[lo_i][0]), MY(ends_px[lo_i][1])])
        hi_m = np.array([MX(ends_px[1 - lo_i][0]), MY(ends_px[1 - lo_i][1])])
        if np.linalg.norm(hi_m - lo_m) > 1e-6:
            d = (hi_m - lo_m) / np.linalg.norm(hi_m - lo_m)
        # run = along d across the outline, width = across it (measured at both ends: flared if they differ)
        from shapely.geometry import LineString
        nrm = np.array([-d[1], d[0]])
        proj = np.array(hull_m.exterior.coords) @ d
        run = float(proj.max() - proj.min())
        centre = centre + d * (0.5 * (proj.max() + proj.min()) - centre @ d)

        def cross_width(u):
            c = centre + d * u
            return float(LineString([c - nrm * 50, c + nrm * 50]).intersection(hull_m).length)
        width_low, width_high = cross_width(-0.45 * run), cross_width(0.45 * run)
        width = max(width_low, width_high)
        if shape == "straight" and abs(width_low - width_high) > 0.08 * width:
            shape = "flared"
        # treads counted from the drawing
        counted = None
        if original is not None:
            try:
                counted = _count_treads(comp, (ox, oy), D_crop, original, s, m_per_opx)
            except Exception as e:
                warnings.append("tread lines could not be read ({})".format(type(e).__name__))
        # written width / run
        sources = {}
        r_px = max(pad, 0.8 * max(h, w))
        if shape == "straight":
            width_low = width_high = width = 0.5 * (width_low + width_high)
        wr = _written_length(toks, cx_px, cy_px, r_px, width)
        if wr:
            k = wr[0] / width
            width_low, width_high = width_low * k, width_high * k
            width, sources["width"] = wr[0], "written {}".format(wr[1])
        else:
            sources["width"] = "measured"
        rr = _written_length(toks, cx_px, cy_px, r_px, run)
        if rr and abs(rr[0] - width) > 1e-6:
            run, sources["run"] = rr[0], "written {}".format(rr[1])
        else:
            sources["run"] = "measured"
        if counted is None and st.get("n_lines"):
            counted = (max(2, st["n_lines"] - 1), None, None)    # tiers between the lines read from the drawing
        pits = []
        for l_ in pit_lab:                                          # the open ground it leads to, in metres
            cs_, _ = cv2.findContours((oi_lab == l_).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs_:
                cpts = max(cs_, key=cv2.contourArea)[:, 0].astype(float)
                pg = Polygon(np.stack([mx(cpts[:, 0]), my(cpts[:, 1])], 1)).buffer(0)
                # an outline that touches itself (a pinch) cleans up into several pieces: keep each real one
                pits.extend(q for q in getattr(pg, "geoms", [pg]) if q.area >= 1.0)
        down = bool(pits) or (kind == "terrace" and STEPPED_AREAS == "down")
        infos.append(dict(kind=kind, shape=shape, hull=hull_m, centre=centre, d=d, run=run, width=width,
                          down=down, pits=pits,
                          width_low=width_low, width_high=width_high,
                          notes=notes, counted=counted, sources=sources, warnings=warnings, direction=direction,
                          lo=lo_m, hi=hi_m))

    # ---- plinth (ground -> floor level)
    lvl = _plinth_from_levels(toks)
    entr = [i for i in infos if i["kind"] == "entrance"]
    for i in infos:                                                 # risers from notes / drawing
        n_note, n_cnt = i["notes"].get("risers"), (i["counted"][0] if i["counted"] else None)
        if i["kind"] == "interior" and n_cnt:
            n_cnt += 1                                              # drawn treads + the riser onto the upper floor
        i["n"], i["sources"]["risers"] = ((n_note, "written on the plan") if n_note else
                                          (n_cnt, "counted from the drawn treads") if n_cnt else (None, None))
    _chain_flights(infos)
    if PLINTH_HEIGHT:
        plinth, psrc = float(PLINTH_HEIGHT), "your setting"
    elif lvl:
        plinth, psrc = lvl, "level mark on the plan"
    elif entr:
        est = [(i["n"] or 3) * i["notes"].get("riser", STAIR_RISE_EXT) for i in entr]
        plinth = float(np.median(est))
        psrc = ("riser note x steps" if any(i["notes"].get("riser") for i in entr)
                else "assumed {:.0f} mm risers x counted steps".format(STAIR_RISE_EXT * 1000))
    else:
        plinth, psrc = 0.0, "none (no entrance steps, no level mark)"

    stairs = []
    for k, i in enumerate(infos):
        kind, w = i["kind"], i["warnings"]
        if kind == "entrance":
            base, total, rsrc = -plinth, plinth, "plinth: " + psrc
            if not i["n"]:
                i["n"] = max(1, int(round(total / STAIR_RISE_EXT)))
                i["sources"]["risers"] = "estimated from the plinth height"
                w.append("number of steps not written or readable: estimated")
            if psrc.startswith("assumed"):
                w.append("plinth height not written: set 'Plinth height' to make the steps exact")
        elif kind == "interior" and "chain_base" in i:
            base, total = i["chain_base"], i["chain_total"]
            rsrc = i.get("chain_rsrc") or "storey height shared by {} connected flights".format(i["chain_size"])
        elif kind == "interior" and i["n"] and "riser" in i["notes"]:
            # count AND height written ("16R @ 150"): the plan says how high the flight climbs
            base, total = 0.0, i["n"] * i["notes"]["riser"]
            rsrc = "written: {} risers x {:.0f} mm".format(i["n"], i["notes"]["riser"] * 1000)
            if abs(total - WALL_HEIGHT) > 0.05:
                w.append("written risers climb {:.2f} m, the storey height setting is {:.2f} m: check (a landing / "
                         "second flight, or another storey height)".format(total, WALL_HEIGHT))
        elif kind == "interior":
            base, total, rsrc = 0.0, WALL_HEIGHT, "storey height (wall height setting)"
            if "fix_treads" in ASSIST and i["n"] and not (0.12 <= total / i["n"] <= 0.21) \
                    and i["sources"].get("risers") != "written on the plan":
                # the converter's own tread count cannot be right for this storey height: do not build it
                w.append("only {} treads could be read on the drawing: risers set from the storey height".format(i["n"] - 1))
                i["n"] = None
            if not i["n"]:
                i["n"] = int(np.clip(round(total / STAIR_RISE), 3, 30))
                i["sources"]["risers"] = "estimated from the storey height"
                w.append("risers not written or readable: estimated at about {:.0f} mm".format(STAIR_RISE * 1000))
        else:
            r = i["notes"].get("riser", STAIR_RISE_EXT)
            if not i["n"]:
                i["n"] = 3
                i["sources"]["risers"] = "assumed"
                w.append("tiers could not be counted: 3 assumed")
            total = r * i["n"]
            base = -total if i["down"] else 0.0
            if i["down"] and plinth > 0.01:
                # steps going down lead to the open ground: they drop the full plinth height
                total, base = plinth, -plinth
                rsrc = "plinth: " + psrc + " split over the drawn steps"
            if not (i["down"] and plinth > 0.01):
                rsrc = "riser note" if "riser" in i["notes"] else "assumed {:.0f} mm per tier".format(r * 1000)
            i["direction"] = ("goes DOWN from the raised floor to the open ground (floor and plinth cut out)" if i["down"]
                              else "rises towards the walls (raised seating)")
            w.append("stepped area going {}: tier height {}; check".format(
                "down" if i["down"] else "up", "written" if "riser" in i["notes"] else "assumed"))
        n = int(i["n"])
        riser = total / n if n else 0.0
        if kind != "terrace" and not (0.10 <= riser <= 0.22):
            w.append("riser works out to {:.0f} mm: check the step count / levels".format(riser * 1000))
        # tread blocks: entrance -> n blocks (top one is the landing at floor level);
        # interior -> n-1 treads (the last riser lands on the upper floor); terrace -> n tiers
        blocks = n - 1 if kind == "interior" else n
        blocks = max(blocks, 1)
        polys = None
        if i["shape"] == "irregular" and i["counted"]:
            _, lab, (X0, Y0) = i["counted"]
            polys = _label_polys(lab, X0, Y0, s, mx, my, m_per_opx)
            polys = [p for p in polys if p is not None]
            if len(polys) != i["counted"][0]:
                polys = None
            else:
                blocks = len(polys)
        if polys is None:
            if i["shape"] == "straight":
                from shapely.geometry import Polygon as _P
                d, c, L, W = i["d"], i["centre"], i["run"], i["width"]
                nrm = np.array([-d[1], d[0]])
                outline = _P([c - d * L / 2 - nrm * W / 2, c + d * L / 2 - nrm * W / 2,
                              c + d * L / 2 + nrm * W / 2, c - d * L / 2 + nrm * W / 2])
            else:
                outline = i["hull"]
            polys = _slice(outline, i["centre"], i["d"], i["run"], blocks)
        treads = []
        for j, p in enumerate(polys):
            if p is None:
                continue
            if kind == "terrace" and i["down"]:
                top = -riser * (j + 1)                         # first tier (atrium side) one step down
            else:
                top = base + riser * (j + 1)
            treads.append({"polygon": _poly_list(p), "z0": round(base, 4), "z1": round(top, 4)})
        tread = i["run"] / blocks
        if "tread" in i["notes"] and abs(tread - i["notes"]["tread"]) > 0.03:
            w.append("tread written as {:.0f} mm, the drawn run gives {:.0f} mm: the model marked {:.2f} m of the "
                     "flight; check its length".format(i["notes"]["tread"] * 1000, tread * 1000, i["run"]))
            i["sources"]["tread"] = "written {:.0f} mm".format(i["notes"]["tread"] * 1000)
        if kind != "terrace" and not (0.22 <= tread <= 0.45) and "tread" not in i["notes"]:
            w.append("tread works out to {:.0f} mm: check".format(tread * 1000))
        outline = i["hull"] if i["shape"] != "straight" else None
        if outline is None:
            d, c, L, W = i["d"], i["centre"], i["run"], i["width"]
            nrm = np.array([-d[1], d[0]])
            ol = [c - d * L / 2 - nrm * W / 2, c + d * L / 2 - nrm * W / 2,
                  c + d * L / 2 + nrm * W / 2, c - d * L / 2 + nrm * W / 2]
            outline_l = [[round(float(x), 4), round(float(y), 4)] for x, y in ol]
        else:
            outline_l = _poly_list(outline)
        c, d, L = i["centre"], i["d"], i["run"]
        stairs.append({
            "id": k, "kind": kind, "shape": i["shape"],
            "outline": outline_l,
            "start": [round(float(v_), 4) for v_ in c - d * L / 2],          # low end (walking line)
            "end": [round(float(v_), 4) for v_ in c + d * L / 2],            # high end
            "width": round(i["width"], 4), "width_low": round(i["width_low"], 4),
            "width_high": round(i["width_high"], 4), "run": round(L, 4),
            "risers": n, "riser": round(riser, 4), "tread": round(tread, 4),
            "base_z": round(base, 4), "top_z": round(0.0 if (kind == "terrace" and i["down"]) else base + total, 4),
            "sunken": bool(kind == "terrace" and i["down"]),
            "pit": [_poly_list(pg) for pg in i.get("pits", [])],      # the open ground the model marked beside it
            "direction": i["direction"],
            "sources": dict(i["sources"], rise=rsrc),
            "treads": treads, "warnings": w,
            "straight_run_fits": bool(i["shape"] == "straight" and kind != "terrace"),
        })
    levels = {"floor": 0.0, "ground": round(-plinth, 4), "plinth": round(plinth, 4), "plinth_source": psrc}
    return stairs, levels


# ----------------------------------------------------------------------------- 3. exact plan in metres
def _snap(v, options, tol):
    best = min(options, key=lambda o: abs(o - v))
    return best if abs(best - v) <= tol * best else v


def _round(v, step):
    return round(round(v / step) * step, 4)


NOTE_WORDS = ("VAULT", "SKY", "SHOWER", "SOAKER", "TUB", "FRIDGE", "FREEZ", "OVEN", "BENCH", "HOOKS",
              "WALL HT", "PK. HT", "CABINET", "BUFFET", "LINEN", "STRG", "WORKSPACE", "PLANTER", "ROOF",
              "OPENING", "ABOVE", "BELOW", "DROP", "UP", "DN", "SCALE", "FLOOR PLAN", "AREA:", "SF")


def _is_note(text):
    t = text.strip().upper()
    if len(re.sub(r"[^A-Z]", "", t)) < 2:
        return True
    return any(t.startswith(w) or (" " + w) in (" " + t) for w in NOTE_WORDS) and not any(
        k in t for k in ("ROOM", "BED", "BATH", "KITCHEN", "LIVING", "DINING", "TOILET", "STORE"))


def _room_name(text):
    t = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", text.strip())
    t = re.sub(r"(?i)^W\.*I?\.*C\.*$", "W.I.C.", t)                         # OCR: W..C. -> W.I.C.
    t = re.sub(r"(?i)(primary|master|guest|kids|main)(bed|living|bath)", r"\1 \2", t)
    if "." in t and len(t) <= 8:
        return t.upper()                                                     # abbreviations: W.I.C., C.R.
    return t.title() if len(t) >= 3 and t.isupper() else (t[:1].upper() + t[1:])


def _split_unsupported(walls, openings, segs, room, s, T):
    """A wall exists only where the model marked wall pixels or an opening. Joining pieces of a wall across a gap
    (to carry a door / window the model marked in it) must not close the rest of the gap: every stretch with no
    model wall pixels and no opening is cut out again (an open porch front stays open)."""
    wallpx = cv2.dilate((room == WALL).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    Hh, Ww = wallpx.shape
    min_gap = 3 * s                       # any break longer than 2-3 px of antialiasing stays open
    if "join_gaps" in ASSIST:             # the same reach join_gaps used to join the pieces: those stay joined,
        min_gap = max(min_gap, 1.6 * T * s)   # wider breaks (an open porch front) are still cut out
    out_w, remap = [], {}
    for i, (w, sg) in enumerate(zip(walls, segs)):
        p0, p1 = np.array(sg["p0"], float), np.array(sg["p1"], float)
        n = max(2, int(np.hypot(*(p1 - p0))))
        t = np.linspace(0, 1, n)
        xs = np.clip(np.round(p0[0] + (p1[0] - p0[0]) * t).astype(int), 0, Ww - 1)
        ys = np.clip(np.round(p0[1] + (p1[1] - p0[1]) * t).astype(int), 0, Hh - 1)
        cov = wallpx[ys, xs].copy()
        a, b = np.array(w["start"], float), np.array(w["end"], float)
        L = float(np.linalg.norm(b - a)) or 1e-9
        for o in openings:
            if o["wall"] == i:
                cov |= np.abs(t * L - o["offset"]) <= o["width"] / 2 + 0.05
        # cut stretches longer than min_gap with no support
        cuts, k = [], 0
        while k < n:
            if not cov[k]:
                j = k
                while j < n and not cov[j]:
                    j += 1
                if (j - k) / n * L >= min_gap:
                    cuts.append((t[k], t[j - 1]))
                k = j
            else:
                k += 1
        if not cuts:
            remap[i] = [(len(out_w), 0.0, 1.0)]
            out_w.append(w)
            continue
        print("  wall {}: {:.2f} m with no model wall pixels and no opening left open (not walled over)".format(
            i, sum(c1 - c0 for c0, c1 in cuts) * L))
        pieces, f = [], 0.0
        for c0, c1 in cuts:
            pieces.append((f, c0)); f = c1
        pieces.append((f, 1.0))
        remap[i] = []
        for f0, f1 in pieces:
            if (f1 - f0) * L < 0.2:
                continue
            nw = dict(w)
            nw["start"] = [round(float(c), 4) for c in a + (b - a) * f0]
            nw["end"] = [round(float(c), 4) for c in a + (b - a) * f1]
            j0, j1 = list(w.get("joined", [False, False]))
            nw["joined"] = [j0 if f0 == 0.0 else False, j1 if f1 == 1.0 else False]
            if "ext" in w:
                nw["ext"] = [w["ext"][0] if f0 == 0.0 else 0.0, w["ext"][1] if f1 == 1.0 else 0.0]
            remap[i].append((len(out_w), f0, f1))
            out_w.append(nw)
    out_o = []
    for o in openings:
        L = float(np.linalg.norm(np.array(walls[o["wall"]]["end"]) - np.array(walls[o["wall"]]["start"]))) or 1e-9
        f = o["offset"] / L
        for k_, f0, f1 in remap.get(o["wall"], []):
            if f0 - 1e-6 <= f <= f1 + 1e-6:
                out_o.append(dict(o, wall=k_, offset=round(o["offset"] - f0 * L, 4)))
                break
    for k_, o in enumerate(out_o):
        o["id"] = k_
    return out_w, out_o


def build_plan(v, sol, toks, room):
    from shapely.geometry import Polygon, Point, LineString
    from shapely.ops import unary_union
    segs = v["walls"]
    if sol is None:          # no readable dimensions -> fallback scale
        doors = [o["u1"] - o["u0"] for o in v["openings"] if o["kind"] == "door"]
        s = DOOR_WIDTH_M / float(np.median(doors)) if doors else 0.2 / v["T"]
        if METERS_PER_PIXEL:
            s = METERS_PER_PIXEL
        gx = sorted({sg["c"] for sg in segs if sg["o"] == "v"})
        gy = sorted({sg["c"] for sg in segs if sg["o"] == "h"})
        sol = {"scale_m_per_px": s, "axes": {"x": {"px": gx, "m": [(g - gx[0]) * s for g in gx], "n_dims": 0},
                                             "y": {"px": gy, "m": [(g - gy[0]) * s for g in gy], "n_dims": 0}},
               "report": [], "fallback": True}
    mx, my = make_mapper(sol, "x"), make_mapper(sol, "y")
    s = sol["scale_m_per_px"]
    MX = lambda q: float(mx(q))
    MY = lambda q: float(my(q))

    # walls: centre-lines meeting at the centre-line of the wall they join (Revit joins them)
    walls = []
    for sg in segs:
        t = (_snap(sg["t"] * s, WALL_THICKNESSES, 0.35) if (WALL_THICKNESSES and "standard_sizes" in ASSIST)
             else _round(sg["t"] * s, 0.005))                 # measured, not snapped to a standard
        a, b = [MX(sg["p0"][0]), MY(sg["p0"][1])], [MX(sg["p1"][0]), MY(sg["p1"][1])]
        walls.append({"start": [round(c, 4) for c in a], "end": [round(c, 4) for c in b], "thickness": t,
                      "height": WALL_HEIGHT, "joined": ["j0" in sg, "j1" in sg]})
    # extensions so solids close the corner (half the joined wall's thickness)
    for w, sg in zip(walls, segs):
        e = []
        for key in ("j0", "j1"):
            if key in sg:
                e.append(round(_snap(sg[key][1] * s, WALL_THICKNESSES, 0.35) / 2 if (WALL_THICKNESSES and "standard_sizes" in ASSIST)
                               else sg[key][1] * s / 2, 4))
            else:
                e.append(0.0)
        w["ext"] = e
    for i, w in enumerate(walls):
        w["id"] = i

    def wall_poly(w):
        a, b = np.array(w["start"]), np.array(w["end"])
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        n = np.array([-d[1], d[0]])
        a2, b2 = a - d * w["ext"][0], b + d * w["ext"][1]
        h = w["thickness"] / 2
        return Polygon([a2 - n * h, b2 - n * h, b2 + n * h, a2 + n * h])

    union = unary_union([wall_poly(w) for w in walls])
    polys = [union] if union.geom_type == "Polygon" else list(union.geoms)
    main = max(polys, key=lambda p: p.area)
    # outline: close door/window-sized gaps (<= 2 m) between wall groups, keep the biggest piece
    # close entrance / door gaps until one outline covers most of the building (open plans with big
    # missing walls need a larger radius than a house with every door detected)
    hull = union.convex_hull
    for r in (1.0, 1.5, 2.0, 3.0, 4.5, 6.0, None):
        if r is None:                     # walls too broken to close: the convex outline of all walls
            footprint = Polygon(hull.exterior)
            break
        closed = union.buffer(r, join_style=2).buffer(-r, join_style=2)
        cpolys = [closed] if closed.geom_type == "Polygon" else list(closed.geoms)
        footprint = Polygon(max(cpolys, key=lambda p: p.area).exterior)
        if footprint.area >= 0.6 * hull.area:
            break
    ring = footprint.exterior
    for w in walls:
        w["external"] = bool(LineString([w["start"], w["end"]]).distance(ring) <= w["thickness"] * 0.75)
    if EXTERNAL_WALL_M or INTERNAL_WALL_M:
        for w in walls:
            w["thickness"] = (EXTERNAL_WALL_M if w["external"] else INTERNAL_WALL_M) or w["thickness"]

    # openings: centre point on the wall centre-line, exact width from the solved grid
    openings = []
    for o in v["openings"]:
        sg, w = segs[o["wall"]], walls[o["wall"]]
        q0 = np.array([MX(o["q0"][0]), MY(o["q0"][1])])
        q1 = np.array([MX(o["q1"][0]), MY(o["q1"][1])])
        a_, d_, _, _ = wall_frame(w)
        along = float(((q0 + q1) / 2 - a_) @ d_)
        centre = list(a_ + d_ * along)                     # exactly on the wall centre-line
        u0, u1 = 0.0, float(np.linalg.norm(q1 - q0))
        width = abs(u1 - u0)
        if o["kind"] == "door" and width < 0.5 and "widen_doors" in ASSIST:
            # the model found a door but marked only part of it (e.g. the hinge / arc): use a standard width
            # centred on the mark, as long as it fits on the wall
            L_w = float(np.linalg.norm(np.array(w["end"]) - np.array(w["start"])))
            std = DOOR_WIDTHS[len(DOOR_WIDTHS) // 2] if DOOR_WIDTHS else 0.9
            room_ = min(along, L_w - along) * 2 - 0.1
            if room_ < 0.6:
                continue
            width = min(std, room_)
        elif width < 0.3:
            continue                                        # too small to cut an opening
        if o["kind"] == "door":
            if "standard_sizes" in ASSIST:
                width = _snap(width, DOOR_WIDTHS, 0.09)
                width = width if width in DOOR_WIDTHS else _round(width, 0.05)
            else:
                width = _round(width, 0.01)                     # as marked
            sill, head = 0.0, DOOR_HEIGHT
        else:
            width = _round(width, 0.05)
            sill, head = WINDOW_SILL, WINDOW_HEAD
        openings.append({"id": len(openings), "type": o["kind"], "wall": o["wall"],
                         "center": [round(c, 4) for c in centre], "offset": round(abs(along), 4),
                         "width": width, "height": round(head - sill, 4), "sill": sill})

    openings.sort(key=lambda o: (o["wall"], o["offset"]))
    merged = []
    for o in openings:
        p = merged[-1] if merged else None
        if "merge_windows" in ASSIST and p and p["wall"] == o["wall"] and p["type"] == o["type"] == "window" and \
                (o["offset"] - o["width"] / 2) - (p["offset"] + p["width"] / 2) < 0.25:
            lo, hi = p["offset"] - p["width"] / 2, o["offset"] + o["width"] / 2
            w_ = walls[p["wall"]]
            a_, d_, _, _ = wall_frame(w_)
            p["width"] = _round(hi - lo, 0.05)
            p["offset"] = round((lo + hi) / 2, 4)
            p["center"] = [round(c, 4) for c in (a_ + d_ * p["offset"])]
            continue
        merged.append(o)
    openings = merged
    walls, openings = _split_unsupported(walls, openings, segs, room, s, v["T"])
    for i, o in enumerate(openings):
        o["id"] = i

    # rooms = closed regions between walls; names from the text written inside them
    NOT_ROOMS = {"UP", "DN", "DOWN", "UP.", "DN."}
    labels = [t for t in toks if t["kind"] == "label"]
    room_labels = [t for t in labels if t["text"].strip().upper() not in NOT_ROOMS]
    rooms = []
    # close door-sized gaps so rooms are closed regions; sizes relative to the wall thickness, so a
    # wrong first scale (fixed afterwards by the room-size check) does not drop every room
    tm = v["T"] * s
    gap = 3.2 * tm                       # closes gaps up to ~1.5 m (single and double doors the model missed)
    shut = union.buffer(gap, join_style=2).buffer(-gap, join_style=2)
    spolys = [shut] if shut.geom_type == "Polygon" else list(shut.geoms)
    holes = [h for pg in spolys for h in pg.interiors]
    for hole in holes:
        poly = Polygon(hole)
        if poly.area < 40 * tm * tm:
            continue
        inside = [t for t in room_labels if poly.contains(Point(MX(t["x"]), MY(t["y"])))
                  and not _is_note(t["text"])]
        # the room title is the biggest text in the room (notes like VAULT / SKYLIGHT are smaller)
        inside.sort(key=lambda t: -t.get("h", 0))
        names = []
        for t in inside:                      # open-plan areas keep every title of the same size
            n = _room_name(t["text"])
            if t.get("h", 0) >= 0.85 * inside[0].get("h", 0) and n not in names and len(names) < 3:
                names.append(n)
        names = names or ["Room {}".format(len(rooms) + 1)]
        p = poly.representative_point()
        rooms.append({"id": len(rooms), "name": " / ".join(names), "area_m2": round(poly.area, 2),
                      "point": [round(p.x, 4), round(p.y, 4)],
                      "polygon": [[round(x, 4), round(y, 4)] for x, y in list(poly.exterior.coords)[:-1]]})

    stairs = []                                          # filled by build_stairs() in main()

    # structural grids (labelled 1..n across, A.. down)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"

    def major(axis):
        """Grid only where a dimension lands or where walls run long (keeps Revit tidy)."""
        load = {}
        for w in walls:
            vert = abs(w["start"][0] - w["end"][0]) < 1e-6
            if (axis == "x") != vert:
                continue
            key = round(w["start"][0] if vert else w["start"][1], 3)
            load[key] = load.get(key, 0.0) + abs((w["end"][1] - w["start"][1]) if vert else (w["end"][0] - w["start"][0]))
        ext = (max(load) - min(load)) if load else 0.0
        keep = sorted(k for k, L in load.items() if L >= 0.25 * ext)
        merged = []
        for k in keep:
            if not merged or k - merged[-1] > 0.5:
                merged.append(k)
        return merged
    xs, ys = major("x"), major("y")
    bx0, by0, bx1, by1 = footprint.bounds
    grids = [{"name": str(i + 1), "start": [x, by0 - 1.5], "end": [x, by1 + 1.5]} for i, x in enumerate(xs)]
    grids += [{"name": letters[i % len(letters)], "start": [bx0 - 1.5, y], "end": [bx1 + 1.5, y]}
              for i, y in enumerate(ys)]

    rep = sol["report"]
    ok = [r for r in rep if r.get("status") == "ok"]
    mapping = {"scale_m_per_px": s, "axes": {a: {"px": [float(q) for q in sol["axes"][a]["px"]],
                                                  "m": [float(q) for q in sol["axes"][a]["m"]]} for a in "xy"}}
    return {"units": "m", "mapping": mapping, "axes": "x right, y down the sheet (Revit script flips y)",
            "level": {"name": "Ground Floor", "elevation": 0.0, "wall_height": WALL_HEIGHT},
            "precision": {"dimensions_read": len([r for r in rep if "written_m" in r]),
                          "dimensions_exact": len(ok), "report": rep,
                          "scale_source": sol.get("source", "written dimensions") if not sol.get("fallback")
                          else "estimated (no dimensions read) - set BUILDING_WIDTH_M or METERS_PER_PIXEL"},
            "walls": walls, "openings": openings, "rooms": rooms, "stairs": stairs, "grids": grids,
            "floor": {"polygon": [[round(x, 4), round(y, 4)] for x, y in list(footprint.exterior.coords)[:-1]],
                      "thickness": SLAB},
            "defaults": {"wall_height": WALL_HEIGHT, "door_height": DOOR_HEIGHT, "window_sill": WINDOW_SILL,
                         "window_head": WINDOW_HEAD, "slab": SLAB}}


# ----------------------------------------------------------------------------- 4. 3D preview mesh (GLB)
def wall_frame(w):
    a, b = np.array(w["start"], float), np.array(w["end"], float)
    d = b - a
    L = float(np.linalg.norm(d))
    d = d / max(L, 1e-9)
    return a, d, np.array([-d[1], d[0]]), L


def pieces(plan):
    by_wall = {}
    for o in plan["openings"]:
        by_wall.setdefault(o["wall"], []).append(o)
    for w in plan["walls"]:
        a, d, n, L = wall_frame(w)
        t = w["thickness"]
        rect = lambda u0, u1, th: [a + d * u0 - n * th / 2, a + d * u1 - n * th / 2,
                                   a + d * u1 + n * th / 2, a + d * u0 + n * th / 2]
        cur = -w["ext"][0]
        for o in sorted(by_wall.get(w["id"], []), key=lambda o: o["offset"]):
            u0, u1 = o["offset"] - o["width"] / 2, o["offset"] + o["width"] / 2
            u0, u1 = max(u0, cur), min(u1, L + w["ext"][1])
            if u1 <= u0:
                continue
            top = o["sill"] + o["height"]
            if u0 > cur:
                yield "wall", rect(cur, u0, t), 0.0, w["height"]
            if o["sill"] > 0:
                yield "wall", rect(u0, u1, t), 0.0, o["sill"]
            if top < w["height"]:
                yield "wall", rect(u0, u1, t), top, w["height"]
            if o["type"] == "door":
                yield "door", rect(u0 + 0.03, u1 - 0.03, 0.05), 0.0, top
            else:
                yield "glass", rect(u0 + 0.03, u1 - 0.03, 0.03), o["sill"], top
            cur = u1
        if cur < L + w["ext"][1]:
            yield "wall", rect(cur, L + w["ext"][1], t), 0.0, w["height"]
    for s in plan["stairs"]:
        for t in s.get("treads", []):
            yield "stairs", t["polygon"], t["z0"], t["z1"]


def prism(corners, z0, z1):
    """Vertical prism over a simple polygon (3+ corners, convex or not), y-up mesh coordinates."""
    c = np.asarray(corners, float)[:, :2]
    if len(c) > 3 and np.allclose(c[0], c[-1]):
        c = c[:-1]
    m = len(c)
    v = np.array([[p[0], z0, p[1]] for p in c] + [[p[0], z1, p[1]] for p in c])
    if m == 4:
        tri = [[0, 1, 2], [0, 2, 3]]
    else:
        import mapbox_earcut as earcut
        idx = earcut.triangulate_float64(c, np.array([m], dtype=np.uint32)).reshape(-1, 3)
        area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
        tri = []
        for a_, b_, c_ in idx:                       # same winding as the outline
            t2 = 0.5 * ((c[b_, 0] - c[a_, 0]) * (c[c_, 1] - c[a_, 1]) - (c[c_, 0] - c[a_, 0]) * (c[b_, 1] - c[a_, 1]))
            tri.append([a_, b_, c_] if (t2 > 0) == (area > 0) else [a_, c_, b_])
    f = [list(t) for t in tri] + [[m + t[0], m + t[2], m + t[1]] for t in tri]
    for i in range(m):
        j = (i + 1) % m
        f += [[i, m + i, j], [j, m + i, m + j]]
    f = np.array(f)
    t = v[f]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        f = f[:, ::-1]
    return v, f


COLORS = {"wall": [235, 232, 225, 255], "door": [150, 95, 55, 255], "glass": [140, 190, 235, 140],
          "stairs": [190, 190, 190, 255], "floor": [205, 185, 150, 255],
          "plinth": [168, 160, 150, 255], "ground": [150, 165, 140, 255],
          "furniture": [176, 132, 92, 255], "plumbing": [240, 242, 246, 255], "appliance": [150, 155, 162, 255]}


def fill_floor_gaps(plan, v, room):
    """Checks the converted plan against the model before anything is built.
    1. floor: every area the model calls room or wall is inside the building -> no empty patches
       where a room is (the outline from the walls alone misses corners whose outer wall was lost).
    2. a broken outer wall is carried on to the next wall, and rooms / notches it closes get floor."""
    from shapely.geometry import Polygon, LineString, Point
    from shapely.ops import unary_union
    T = v["T"]
    mx, my = make_mapper(plan["mapping"], "x"), make_mapper(plan["mapping"], "y")
    floor0 = Polygon(plan["floor"]["polygon"]).buffer(0)
    _fill_floor_gaps(plan, v, room, T, mx, my)
    # stairs outside the building stay outside: the added floor never covers them
    st_out = [Polygon(st["outline"]).buffer(0.1, join_style=2) for st in plan.get("stairs", [])
              if st["kind"] in ("entrance",) or (st["kind"] == "terrace" and not st.get("sunken"))]
    if st_out:
        new = Polygon(plan["floor"]["polygon"]).buffer(0)
        added = new.difference(floor0).difference(unary_union(st_out))
        new = unary_union([floor0, added])
        if new.geom_type != "Polygon":
            new = max(new.geoms, key=lambda g: g.area)
        new = Polygon(new.exterior).simplify(0.03)
        plan["floor"]["polygon"] = [[round(float(x), 4), round(float(y), 4)] for x, y in list(new.exterior.coords)[:-1]]


def _fill_floor_gaps(plan, v, room, T, mx, my):
    from shapely.geometry import Polygon, LineString, Point
    from shapely.ops import unary_union
    # ---- 1. floor
    bld = ((room >= 2) & (room <= 11)).astype(np.uint8)
    k = int(2 * T) | 1
    bld = cv2.morphologyEx(bld, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stt, _ = cv2.connectedComponentsWithStats(bld, 8)
    floor = Polygon(plan["floor"]["polygon"]).buffer(0)
    if n > 1:
        big = 1 + int(np.argmax(stt[1:, cv2.CC_STAT_AREA]))
        cs, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
        mpoly = Polygon([(float(mx(x)), float(my(y))) for x, y in c]).buffer(0).simplify(0.05)
        gaps = mpoly.buffer(0).difference(floor).buffer(-0.3).buffer(0.3)     # thin slivers along walls are not gaps
        gaps = [g for g in getattr(gaps, "geoms", [gaps]) if g.area > 1.0 and g.buffer(0.05).intersects(floor)]
        new = unary_union([floor] + [g.buffer(0.05) for g in gaps])
        if new.geom_type != "Polygon":
            new = max(new.geoms, key=lambda g: g.area)
        new = Polygon(new.exterior).simplify(0.03)
        added = new.area - floor.area
        if added > 0.5:
            print("  floor check: floor filled where the model sees rooms but the wall outline left a gap (+{:.1f} m2)".format(added))
            plan["floor"]["polygon"] = [[round(float(x), 4), round(float(y), 4)] for x, y in list(new.exterior.coords)[:-1]]
            floor = new
    # a broken outer wall: a wall end that stops in the open, with another wall ahead on the same line
    # and the gap OUTSIDE the floor (so it is not a doorway) -> carry the wall on until it meets that wall
    lines0 = [LineString([w["start"], w["end"]]) for w in plan["walls"]]
    closed = 0
    for i, w in enumerate(plan["walls"]):
        a, b = np.array(w["start"], float), np.array(w["end"], float)
        L = np.linalg.norm(b - a)
        if L < 0.3:
            continue
        d = (b - a) / L
        for end, sgn in (("end", 1), ("start", -1)):
            p = b if sgn > 0 else a
            if any(lines0[j].distance(Point(p)) < 0.3 for j in range(len(lines0)) if j != i):
                continue                                          # already meets a wall
            ray = LineString([p, p + d * sgn * 4.0])
            hits = [(ray.intersection(lines0[j]), j) for j in range(len(lines0)) if j != i and ray.intersects(lines0[j])]
            hits = [(Point(p).distance(h), h) for h, j in hits if h.geom_type == "Point"]
            if not hits:
                continue
            dist_, h = min(hits, key=lambda t: t[0])
            gap = LineString([p, (h.x, h.y)])
            # a door / window gap: the same wall carries on further along the line -> never close it
            def parallel_ahead(j):
                wj = plan["walls"][j]
                dj = np.subtract(wj["end"], wj["start"]); dj = dj / max(np.linalg.norm(dj), 1e-9)
                return abs(np.dot(dj, d)) > 0.98 and lines0[j].distance(LineString([p, p + d * sgn * 6.0])) < 0.4
            if any(parallel_ahead(j) for j in range(len(lines0)) if j != i):
                continue
            mid = gap.interpolate(0.5, normalized=True)
            if dist_ > 0.3 and floor.distance(mid) > 0.3 and gap.difference(floor.buffer(-0.15)).length > 0.8 * gap.length:
                w[end] = [round(h.x, 4), round(h.y, 4)]
                lines0[i] = LineString([w["start"], w["end"]])
                a, b = np.array(w["start"], float), np.array(w["end"], float)
                closed += 1
    if closed:
        print("  floor check: {} broken outer wall(s) carried on to the next wall".format(closed))
    # rooms closed by walls (door gaps bridged) belong to the building too
    wl = unary_union([LineString([w["start"], w["end"]]).buffer(w["thickness"] / 2 + 0.5, cap_style=2, join_style=2) for w in plan["walls"]])
    cells = [Polygon(r).buffer(0.45, join_style=2) for g in getattr(wl, "geoms", [wl]) for r in g.interiors]
    cells = [c for c in cells if c.area > 1.0 and c.difference(floor).area > 0.5]
    if cells:
        new = unary_union([floor] + cells)
        if new.geom_type != "Polygon":
            new = max(new.geoms, key=lambda g: g.area)
        new = Polygon(new.exterior).simplify(0.03)
        print("  floor check: {} room(s) closed by walls were outside the floor -> floor added (+{:.1f} m2)".format(
            len(cells), new.area - floor.area))
        plan["floor"]["polygon"] = [[round(float(x), 4), round(float(y), 4)] for x, y in list(new.exterior.coords)[:-1]]
        floor = new


    # notches in the outline whose open side is closed by a wall are rooms too
    wl2 = unary_union([LineString([w["start"], w["end"]]).buffer(w["thickness"] / 2 + 0.5) for w in plan["walls"]])
    notch = floor.convex_hull.difference(floor.buffer(0.02))
    added = []
    for g in getattr(notch, "geoms", [notch]):
        if g.area < 1.0:
            continue
        mouth = g.exterior.difference(floor.buffer(0.1))
        if mouth.length > 0.3 and mouth.intersection(wl2).length > 0.7 * mouth.length:
            added.append(g.buffer(0.03, join_style=2))
    if added:
        new = unary_union([floor] + added)
        if new.geom_type != "Polygon":
            new = max(new.geoms, key=lambda g: g.area)
        new = Polygon(new.exterior).simplify(0.03)
        print("  floor check: {} notch(es) closed off by walls were left empty -> floor added (+{:.1f} m2)".format(
            len(added), new.area - floor.area))
        plan["floor"]["polygon"] = [[round(float(x), 4), round(float(y), 4)] for x, y in list(new.exterior.coords)[:-1]]
        floor = new


def open_ground(plan):
    """Steps that go down lead to an open space at ground level.
    For each group of down-steps: find the side that faces the nearest walls (that is the low side),
    sweep the steps that way until the walls stop them -> that space is left empty (no slab, no plinth),
    re-order the tiers so they fall from the floor towards it. Returns the slab openings (steps + space)."""
    from shapely.geometry import Polygon, LineString
    from shapely.ops import unary_union
    from shapely import affinity
    down = [st for st in plan["stairs"] if st.get("sunken")]
    if not down:
        return []
    walls = unary_union([Polygon(q).buffer(0) for cat, q, z0, z1 in pieces(plan) if cat == "wall"])
    floor = Polygon(plan["floor"]["polygon"]).buffer(0)
    free = floor.difference(walls.buffer(0.02))
    pl = float(plan["levels"].get("plinth", 0.0))
    holes = []
    for st in down:
        ol = Polygon(st["outline"]).buffer(0)
        a, b = np.array(st["start"]), np.array(st["end"])
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        c = np.array(ol.centroid.coords[0])
        pit = unary_union([Polygon(q).buffer(0) for q in st.get("pit", []) if len(q) >= 3])
        if not pit.is_empty:
            # the model marked the open ground: cut out exactly that, tiers fall towards it
            pc = np.array(pit.centroid.coords[0])
            dn = (pc - c) / max(np.linalg.norm(pc - c), 1e-9)
            space = pit
            st["open_ground"] = round(float(space.difference(ol).area), 2)
            st["direction"] = "goes DOWN from the raised floor ({:+.2f}) to the open ground ({:+.2f})".format(0.0, -pl)
            trs = sorted(st["treads"], key=lambda tr: float(np.mean(np.array(tr["polygon"]) @ dn)))
            n = len(trs)
            depth = float(st.get("depth_user") or 0) or (pl if pl > 0.01 else abs(float(st.get("base_z", 0.0))) or 0.15 * (n + 1))
            rise = depth / (n + 1)                       # n tiers between floor and pit = n + 1 risers
            for r, tr in enumerate(trs):                 # nearest the floor first
                tr["z0"] = round(-depth, 4)
                tr["z1"] = round(-rise * (r + 1), 4)
            st["treads"], st["riser"], st["risers"] = trs, round(rise, 4), n + 1
            st["base_z"], st["top_z"] = round(-depth, 4), 0.0
            st["pit_depth"] = round(depth, 4)
            holes.append(unary_union([ol, space]).buffer(0))
            continue
        best = None
        for sgn in (1, -1):                              # how far can the area sweep each way before a wall?
            dn = d * sgn
            reach = 6.0
            for t in np.arange(0.2, 6.01, 0.2):
                moved = affinity.translate(ol, *(dn * t))
                if moved.intersection(walls).area > 0.15 * ol.area or not floor.buffer(0.05).contains(moved.centroid):
                    reach = t
                    break
            if best is None or reach < best[0]:
                best = (reach, dn)
        reach, dn = best
        sweep = unary_union([affinity.translate(ol, *(dn * t)) for t in np.linspace(0, reach, 12)]).convex_hull
        cell = [g for g in getattr(free, "geoms", [free]) if g.intersects(ol)]
        space = sweep.intersection(unary_union(cell)) if cell else sweep
        st["open_ground"] = round(float(space.difference(ol).area), 2)
        trs = sorted(st["treads"], key=lambda tr: float(np.mean(np.array(tr["polygon"]) @ dn)))
        n = len(trs)
        if st.get("depth_user"):
            # the architect set the depth: n tiers between floor and open ground = n + 1 risers
            depth = float(st["depth_user"])
            rise = depth / (n + 1)
            for r, tr in enumerate(trs):
                tr["z0"], tr["z1"] = round(-depth, 4), round(-rise * (r + 1), 4)
            st["riser"], st["risers"], st["base_z"], st["top_z"] = round(rise, 4), n + 1, round(-depth, 4), 0.0
            st["direction"] = "goes DOWN from the floor (+0.00) to the open ground ({:+.2f})".format(-depth)
        else:
            st["direction"] = "goes DOWN from the raised floor ({:+.2f}) to the open ground ({:+.2f})".format(0.0, -pl)
            # tiers: highest next to the floor, lowest next to the open space
            for r, tr in enumerate(trs):
                tr["z0"] = round(-pl, 4) if pl else tr["z0"]
                tr["z1"] = round(-st["riser"] * (r + 1), 4) if r < n - 1 else round(-pl + st["riser"], 4) if pl else tr["z1"]
        st["treads"] = trs
        holes.append(unary_union([ol, space]).buffer(0))
    merged = unary_union(holes).buffer(0.01).buffer(-0.01)
    out = []
    for g in getattr(merged, "geoms", [merged]):
        g = g.simplify(0.02)
        if g.area > 0.3:
            out.append([[round(float(x), 4), round(float(y), 4)] for x, y in list(g.exterior.coords)[:-1]])
    print("  open ground left for {} down-going step areas: {:.1f} m2 (floor + plinth cut out)".format(
        len(down), sum(Polygon(o).area for o in out)))
    return out


def build_glb(plan, path, extra=None):
    import trimesh
    from shapely.geometry import Polygon
    parts = {}
    for cat, quad, z0, z1 in pieces(plan):
        vv, ff = prism(quad, z0, z1)
        parts.setdefault(cat, []).append(trimesh.Trimesh(vv, ff, process=False))
    fpoly = Polygon([(x, -y) for x, y in plan["floor"]["polygon"]]).buffer(0)
    for h in plan["floor"].get("holes", []):         # steps going down + the open ground they lead to
        fpoly = fpoly.difference(Polygon([(x, -y) for x, y in h]).buffer(0))
    fpieces = [fpoly] if fpoly.geom_type == "Polygon" else [q for q in getattr(fpoly, "geoms", []) if q.area > 0.05]
    fl = trimesh.util.concatenate([trimesh.creation.extrude_polygon(q, SLAB) for q in fpieces])
    fl.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    fl.apply_translation([0, -SLAB, 0])
    parts["floor"] = [fl]
    pl = float(plan.get("levels", {}).get("plinth", 0.0))
    if pl > 0.01:                       # building raised on a plinth, entrance steps come down to the ground
        fp = Polygon([(x, -y) for x, y in plan["floor"]["polygon"]]).buffer(0)
        for h in plan["floor"].get("holes", []):
            fp = fp.difference(Polygon([(x, -y) for x, y in h]).buffer(0))
        fp = max(getattr(fp, "geoms", [fp]), key=lambda g: g.area) if fp.geom_type != "Polygon" else fp
        if pl > SLAB + 0.01:
            pb = trimesh.creation.extrude_polygon(fp, pl - SLAB)
            pb.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
            pb.apply_translation([0, -pl, 0])
            parts["plinth"] = [pb]
        xs = [p[0] for p in plan["floor"]["polygon"]] + [q[0] for st in plan["stairs"] for q in st["outline"]]
        ys = [p[1] for p in plan["floor"]["polygon"]] + [q[1] for st in plan["stairs"] for q in st["outline"]]
        g = [[min(xs) - 3, min(ys) - 3], [max(xs) + 3, min(ys) - 3], [max(xs) + 3, max(ys) + 3], [min(xs) - 3, max(ys) + 3]]
        vv, ff = prism(g, -pl - 0.05, -pl)
        parts["ground"] = [trimesh.Trimesh(vv, ff, process=False)]
    scene = trimesh.Scene()
    for cat, ms in parts.items():
        m = trimesh.util.concatenate(ms)
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile(COLORS[cat], (len(m.faces), 1)))
        scene.add_geometry(m, geom_name=cat)
    for cat, m in (extra or {}).items():
        scene.add_geometry(m.copy(), geom_name=cat)
    scene.export(path)
    return scene


# ----------------------------------------------------------------------------- 4b. faithful projection of the model's masks
def mask_polygons(mask, mx, my, eps_px=1.0):
    """Binary mask -> shapely polygons in metres (holes kept), via the OCR-solved px->m mapping."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    hier = hier[0]
    to_m = lambda c: [(float(mx(x)), float(my(y))) for x, y in cv2.approxPolyDP(c, eps_px, True)[:, 0]]
    polys = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1 or len(c) < 3:
            continue
        holes, k = [], hier[i][2]
        while k != -1:
            if len(cs[k]) >= 3:
                h = to_m(cs[k])
                if len(h) >= 3:
                    holes.append(h)
            k = hier[k][0]
        shell = to_m(c)
        if len(shell) >= 3:
            p = Polygon(shell, holes).buffer(0)
            if not p.is_empty:
                polys.append(p)
    return unary_union(polys) if polys else None


def build_faithful(v, icon, mapping, path, extra=None):
    """Every wall/door/window pixel the model predicted, extruded to its height. Nothing is dropped."""
    import trimesh
    mx, my = make_mapper(mapping, "x"), make_mapper(mapping, "y")
    wall = v["model_wall"]
    T = v["T"]
    near = cv2.dilate(wall.astype(np.uint8), np.ones((int(2 * T),) * 2, np.uint8)) > 0
    lab, _ = ndimage.label(np.isin(icon, [WIN, DOOR]))
    keep = np.unique(lab[near & (lab > 0)])
    keep = keep[keep > 0]
    door = np.isin(lab, keep) & (icon == DOOR) & ~wall
    win = np.isin(lab, keep) & (icon == WIN) & ~wall
    stairs = (icon == STAIRS)
    layers = [("wall", wall, 0.0, WALL_HEIGHT),
              ("wall", door, DOOR_HEIGHT, WALL_HEIGHT), ("door", door, 0.0, DOOR_HEIGHT),
              ("wall", win, 0.0, WINDOW_SILL), ("glass", win, WINDOW_SILL, WINDOW_HEAD),
              ("wall", win, WINDOW_HEAD, WALL_HEIGHT), ("stairs", stairs, 0.0, 0.05)]
    parts = {}
    for cat, mask, z0, z1 in layers:
        if not mask.any() or z1 <= z0:
            continue
        geom = mask_polygons(mask, mx, my)
        if geom is None:
            continue
        for p in ([geom] if geom.geom_type == "Polygon" else list(geom.geoms)):
            if p.area < 1e-4:
                continue
            from shapely.geometry import Polygon
            flipped = Polygon([(x, -y) for x, y in p.exterior.coords],
                              [[(x, -y) for x, y in r.coords] for r in p.interiors])
            try:
                m = trimesh.creation.extrude_polygon(flipped, z1 - z0)
            except Exception:
                continue
            m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
            m.apply_translation([0, z0, 0])
            parts.setdefault(cat, []).append(m)
    scene = trimesh.Scene()
    for cat, ms in parts.items():
        m = trimesh.util.concatenate(ms)
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile(COLORS[cat], (len(m.faces), 1)))
        scene.add_geometry(m, geom_name=cat)
    for cat, m in (extra or {}).items():
        scene.add_geometry(m.copy(), geom_name=cat)
    scene.export(path)
    return scene


# ----------------------------------------------------------------------------- 5. IFC with wall/door/window types
def build_ifc(plan, path):
    from ifcopenshell.api import root, unit, context, aggregate, spatial, geometry, feature, project, material
    from ifcopenshell.api import type as ifctype
    f = project.create_file(version="IFC4")
    proj = root.create_entity(f, ifc_class="IfcProject", name="Floorplan to Revit")
    unit.assign_unit(f, units=[unit.add_si_unit(f, unit_type="LENGTHUNIT"),
                               unit.add_si_unit(f, unit_type="AREAUNIT")])
    model = context.add_context(f, context_type="Model")
    body = context.add_context(f, context_type="Model", context_identifier="Body",
                               target_view="MODEL_VIEW", parent=model)
    axis_ctx = context.add_context(f, context_type="Plan", context_identifier="Axis",
                                   target_view="GRAPH_VIEW", parent=model)
    site = root.create_entity(f, ifc_class="IfcSite", name="Site")
    bldg = root.create_entity(f, ifc_class="IfcBuilding", name="Building")
    storey = root.create_entity(f, ifc_class="IfcBuildingStorey", name=plan["level"]["name"])
    storey.Elevation = 0.0
    aggregate.assign_object(f, products=[site], relating_object=proj)
    aggregate.assign_object(f, products=[bldg], relating_object=site)
    aggregate.assign_object(f, products=[storey], relating_object=bldg)
    for e in (site, bldg, storey):
        geometry.edit_object_placement(f, product=e, matrix=np.eye(4))
    masonry = material.add_material(f, name="Masonry", category="brick")

    def M(origin, d2, z=0.0):
        x_ax = np.array([d2[0], -d2[1], 0.0]); z_ax = np.array([0.0, 0.0, 1.0])
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2] = x_ax, np.cross(z_ax, x_ax), z_ax
        m[:3, 3] = [origin[0], -origin[1], z]
        return m

    wall_types = {}

    def wall_type(t):
        key = int(round(t * 1000))
        if key not in wall_types:
            wt = root.create_entity(f, ifc_class="IfcWallType", name="Masonry {} mm".format(key),
                                    predefined_type="STANDARD")
            ls = material.add_material_set(f, name="Masonry {} mm".format(key), set_type="IfcMaterialLayerSet")
            layer = material.add_layer(f, layer_set=ls, material=masonry)
            material.edit_layer(f, layer=layer, attributes={"LayerThickness": t})
            material.assign_material(f, products=[wt], type="IfcMaterialLayerSet", material=ls)
            wall_types[key] = wt
        return wall_types[key]

    ifc_walls = {}
    for w in plan["walls"]:
        a, d, n, L = wall_frame(w)
        e = root.create_entity(f, ifc_class="IfcWall", name="Wall {}".format(w["id"]), predefined_type="STANDARD")
        ifctype.assign_type(f, related_objects=[e], relating_type=wall_type(w["thickness"]))
        start = a - d * w["ext"][0]
        length = L + w["ext"][0] + w["ext"][1]
        geometry.assign_representation(f, product=e, representation=geometry.add_wall_representation(
            f, context=body, length=length, height=w["height"], thickness=w["thickness"],
            offset=-w["thickness"] / 2))
        geometry.assign_representation(f, product=e, representation=geometry.add_axis_representation(
            f, context=axis_ctx, axis=[(0.0, 0.0), (length, 0.0)]))
        geometry.edit_object_placement(f, product=e, matrix=M(start, d))
        spatial.assign_container(f, products=[e], relating_structure=storey)
        ifc_walls[w["id"]] = (e, start, d, w)

    op_types = {}
    IFC_DOOR_OPERATION = {"single_door": "SINGLE_SWING", "double_door": "DOUBLE_DOOR_SINGLE_SWING",
                          "sliding_door": "SLIDING", "parent_child_door": "UNEQUAL_DOUBLE_SWING"}
    for o in plan["openings"]:
        e_wall, start, d, w = ifc_walls[o["wall"]]
        org = np.array(w["start"]) + d * (o["offset"] - o["width"] / 2)
        op = root.create_entity(f, ifc_class="IfcOpeningElement", name="Opening {}".format(o["id"]))
        geometry.assign_representation(f, product=op, representation=geometry.add_wall_representation(
            f, context=body, length=o["width"], height=o["height"], thickness=w["thickness"] + 0.2,
            offset=-(w["thickness"] + 0.2) / 2))
        geometry.edit_object_placement(f, product=op, matrix=M(org, d, o["sill"]))
        feature.add_feature(f, feature=op, element=e_wall)
        cls = "IfcDoor" if o["type"] == "door" else "IfcWindow"
        key = (cls, int(o["width"] * 1000), int(o["height"] * 1000), o.get("door_type") or "")
        if key not in op_types:
            op_types[key] = root.create_entity(f, ifc_class=cls + "Type", name="{}{} {} x {}".format(
                cls[3:], " " + key[3].replace("_door", "").replace("_", "-") if key[3] else "", key[1], key[2]))
        fill = root.create_entity(f, ifc_class=cls, name="{} {}".format(cls[3:], o["id"]))
        fill.OverallWidth, fill.OverallHeight = o["width"], o["height"]
        if cls == "IfcDoor" and o.get("door_type"):
            # the hinge side is not known from the symbol class alone: user-defined where IFC needs a side
            op_ = IFC_DOOR_OPERATION.get(o["door_type"])
            if op_ in ("DOUBLE_DOOR_SINGLE_SWING",):
                fill.OperationType = op_
            elif op_:
                fill.OperationType, fill.UserDefinedOperationType = "USERDEFINED", op_
        ifctype.assign_type(f, related_objects=[fill], relating_type=op_types[key])
        geometry.assign_representation(f, product=fill, representation=geometry.add_wall_representation(
            f, context=body, length=o["width"], height=o["height"], thickness=0.05, offset=-0.025))
        geometry.edit_object_placement(f, product=fill, matrix=M(org, d, o["sill"]))
        feature.add_filling(f, opening=op, element=fill)
        spatial.assign_container(f, products=[fill], relating_structure=storey)

    # ---- floor: structural slab + finish flooring on top, both open where steps go down to the ground
    from ifcopenshell.api import style as ifcstyle
    from shapely.geometry import Polygon as _Pg, LineString as _Ls
    from shapely.ops import split as _split, unary_union as _uu
    fpoly = _Pg(plan["floor"]["polygon"]).buffer(0)
    for h in plan["floor"].get("holes", []):
        fpoly = fpoly.difference(_Pg(h).buffer(0))

    def no_voids(g):                                 # IFC slab outlines here are single loops: cut through each void
        out, todo = [], list(getattr(g, "geoms", [g]))
        while todo:
            q = todo.pop()
            if q.geom_type != "Polygon" or q.area < 0.05:
                continue
            if not q.interiors:
                out.append(q)
                continue
            cx = _Pg(q.interiors[0]).centroid.x
            y0, y1 = q.bounds[1] - 1, q.bounds[3] + 1
            todo += list(_split(q, _Ls([(cx, y0), (cx, y1)])).geoms)
        return out

    concrete = material.add_material(f, name="Concrete slab", category="concrete")
    tiles = material.add_material(f, name="Vitrified floor tiles 600 x 600", category="tile")

    def colour(mat, rgb, name):
        st = ifcstyle.add_style(f, name=name)
        ifcstyle.add_surface_style(f, style=st, ifc_class="IfcSurfaceStyleShading",
                                   attributes={"SurfaceColour": {"Name": None, "Red": rgb[0], "Green": rgb[1], "Blue": rgb[2]}})
        ifcstyle.assign_material_style(f, material=mat, style=st, context=body)
    colour(concrete, (0.62, 0.62, 0.6), "Concrete")
    colour(tiles, (0.86, 0.78, 0.64), "Floor tiles")
    FINISH = 0.02
    pieces_ = no_voids(fpoly)
    for k, q in enumerate(pieces_):
        poly = [(x, -y) for x, y in list(q.exterior.coords)[:-1]]
        slab = root.create_entity(f, ifc_class="IfcSlab", name="Ground floor slab" + (" {}".format(k + 1) if len(pieces_) > 1 else ""),
                                  predefined_type="FLOOR")
        geometry.assign_representation(f, product=slab, representation=geometry.add_slab_representation(
            f, context=body, depth=SLAB - FINISH, polyline=poly))
        mm = np.eye(4); mm[2, 3] = -SLAB
        geometry.edit_object_placement(f, product=slab, matrix=mm)
        material.assign_material(f, products=[slab], material=concrete)
        spatial.assign_container(f, products=[slab], relating_structure=storey)
        fin = root.create_entity(f, ifc_class="IfcCovering", name="Flooring - vitrified tiles" + (" {}".format(k + 1) if len(pieces_) > 1 else ""),
                                 predefined_type="FLOORING")
        geometry.assign_representation(f, product=fin, representation=geometry.add_slab_representation(
            f, context=body, depth=FINISH, polyline=poly))
        mm = np.eye(4); mm[2, 3] = -FINISH
        geometry.edit_object_placement(f, product=fin, matrix=mm)
        material.assign_material(f, products=[fin], material=tiles)
        spatial.assign_container(f, products=[fin], relating_structure=storey)
    for r in plan["rooms"]:
        sp = root.create_entity(f, ifc_class="IfcSpace", name=r["name"])
        sp.LongName = "{} ({} m2)".format(r["name"], r["area_m2"])
        geometry.assign_representation(f, product=sp, representation=geometry.add_slab_representation(
            f, context=body, depth=WALL_HEIGHT, polyline=[(x, -y) for x, y in r["polygon"]]))
        geometry.edit_object_placement(f, product=sp, matrix=np.eye(4))
        aggregate.assign_object(f, products=[sp], relating_object=storey)
    ifc_cls = {"furniture": "IfcFurniture", "plumbing": "IfcSanitaryTerminal", "appliance": "IfcElectricAppliance"}
    for fu in plan.get("furniture", []):
        c = np.array(fu["corners"], float)
        e01, e12 = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
        d = (c[1] - c[0]) / e01 if e01 >= e12 else (c[2] - c[1]) / e12
        ctr = np.array(fu["center"])
        el = root.create_entity(f, ifc_class=ifc_cls.get(fu["category"], "IfcFurniture"),
                                name=fu["type"].replace("_", " ").title())
        geometry.assign_representation(f, product=el, representation=geometry.add_wall_representation(
            f, context=body, length=fu["width"], height=fu["height"], thickness=fu["depth"], offset=-fu["depth"] / 2))
        geometry.edit_object_placement(f, product=el, matrix=M(ctr - d * fu["width"] / 2, d))
        spatial.assign_container(f, products=[el], relating_structure=storey)
    for k, s in enumerate(plan["stairs"]):
        verts, faces, off = [], [], 0
        for _, quad, z0, z1 in pieces({"walls": [], "openings": [], "stairs": [s]}):
            vv, ff = prism(quad, z0, z1)
            verts += [[p[0], -p[2], p[1]] for p in vv]
            faces += [[int(i) + off for i in tri] for tri in ff]
            off += len(vv)
        st = root.create_entity(f, ifc_class="IfcStair", name="Stair {}".format(k))
        geometry.assign_representation(f, product=st, representation=geometry.add_mesh_representation(
            f, context=body, vertices=[verts], faces=[faces]))
        geometry.edit_object_placement(f, product=st, matrix=np.eye(4))
        spatial.assign_container(f, products=[st], relating_structure=storey)
    f.write(path)


# ----------------------------------------------------------------------------- 6. previews + report
def _render3d(ax3, scene, title):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    tris, cols = [], []
    for name, g in scene.geometry.items():
        if name == "ground" or name not in COLORS:
            continue                      # a flat sheet hides the walls in this simple renderer
        t = g.vertices[g.faces][:, :, [0, 2, 1]] * [1, -1, 1]
        tris.append(t); cols.append(np.tile(np.array(COLORS[name]) / 255.0, (len(t), 1)))
    tris, cols = np.vstack(tris), np.vstack(cols)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    cols[:, :3] *= (0.55 + 0.45 * np.clip(nrm @ np.array([0.35, -0.45, 0.82]), 0, 1))[:, None]
    ax3.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolors=cols, linewidths=0.3))
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    ax3.set_xlim(lo[0], hi[0]); ax3.set_ylim(lo[1], hi[1]); ax3.set_zlim(lo[2], hi[2])
    ax3.set_box_aspect(tuple(hi - lo)); ax3.set_axis_off(); ax3.view_init(elev=40, azim=-60)
    ax3.set_title(title, fontsize=14)


def previews(img, v, plan, sol, scene, faithful, out_dir):
    if PREVIEW_3D:
        fig = plt.figure(figsize=(30, 10))
        ax = fig.add_subplot(1, 3, 1)
    else:                                       # 2D check only: the 3D renders are slow and the website has a viewer
        fig = plt.figure(figsize=(12, 12 * img.shape[0] / img.shape[1]))
        ax = fig.add_subplot(1, 1, 1)
    ax.imshow(img); ax.axis("off")
    ax.set_title("model walls kept {:.1f}%, added {:.1f}%  (yellow = model wall not in Revit walls, "
                 "cyan = Revit wall the model did not mark)".format(100 * v["coverage"], 100 * v.get("added", 0)),
                 fontsize=13)
    mp = plan["mapping"]
    for axis in ("x", "y"):
        for px, m in zip(mp["axes"][axis]["px"], mp["axes"][axis]["m"]):
            if axis == "x":
                ax.axvline(px, color="m", lw=0.5, ls="--")
            else:
                ax.axhline(px, color="m", lw=0.5, ls="--")
    for sg in v["walls"]:
        p0, p1 = np.array(sg["p0"]), np.array(sg["p1"])
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
        n = np.array([-d[1], d[0]]) * sg["t"] / 2
        ax.add_patch(plt.Polygon([p0 - n, p1 - n, p1 + n, p0 + n], fc=(0.9, 0.1, 0.1, 0.45), ec="r", lw=0.6))
    miss = np.zeros(v["missed"].shape + (4,))
    miss[v["missed"]] = (1.0, 0.85, 0.0, 1.0)
    if v.get("extra") is not None:
        miss[v["extra"]] = (0.0, 0.85, 1.0, 1.0)
    ax.imshow(miss)
    if PREVIEW_3D:
        _render3d(fig.add_subplot(1, 3, 2, projection="3d"), faithful, "3D straight from the model (model_faithful.glb)")
        _render3d(fig.add_subplot(1, 3, 3, projection="3d"), scene, "Revit-ready walls (plan.json / model.ifc)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "preview.png"), dpi=80)
    plt.show()
    plt.close(fig)                              # a server makes many of these: free the figure


def print_report(plan):
    pr = plan["precision"]
    print("\n=== PRECISION ({}) ===".format(pr["scale_source"]))
    for r in pr["report"]:
        if "written_m" in r and r["status"] == "superseded":
            print("  ..  {:<15} {}  {:<22} written {:>7.3f} m  (read; one scale is used for the whole sheet)".format(
                r.get("kind", "dimension"), r["axis"], r["text"][:22], r["written_m"]))
        elif "written_m" in r:
            mark = "OK " if r["status"] == "ok" else ("-- " if r["status"].startswith("rejected") else "!! ")
            print("  {} {:<15} {}  {:<22} written {:>7.3f} m  model {:>7.3f} m  error {:+7.1f} mm{}".format(
                mark, r.get("kind", "dimension"), r["axis"], r["text"][:22], r["written_m"], r["model_m"],
                r["error_mm"], "  (rejected: conflicts)" if r["status"].startswith("rejected") else ""))
        else:
            print("  ?? {}: {} {}".format(r["axis"], r["text"], r.get("status", "")))
    if any(r.get("status") == "superseded" for r in pr["report"]):
        print("  scale: {} written dimensions read; one scale for the whole sheet from the {}".format(
            pr["dimensions_read"], pr["scale_source"]))
    else:
        print("  {}/{} written dimensions reproduced exactly".format(pr["dimensions_exact"], pr["dimensions_read"]))
    nd = sum(o["type"] == "door" for o in plan["openings"])
    nw = len(plan["openings"]) - nd
    xs = [c for w in plan["walls"] for c in (w["start"][0], w["end"][0])]
    ys = [c for w in plan["walls"] for c in (w["start"][1], w["end"][1])]
    print("\n=== MODEL ===\n  walls {} ({} external) | doors {} | windows {} | rooms {} | stairs {} | grids {}".format(
        len(plan["walls"]), sum(w["external"] for w in plan["walls"]), nd, nw, len(plan["rooms"]),
        len(plan["stairs"]), len(plan["grids"])))
    print("  building size {:.3f} x {:.3f} m (wall centre-lines)".format(max(xs) - min(xs), max(ys) - min(ys)))
    for r in plan["rooms"]:
        print("  room: {:<34} {:>6.2f} m2".format(r["name"], r["area_m2"]))
    print("  model wall pixels kept in Revit walls: {:.1f}%".format(100 * plan.get("coverage", 0)))
    print("  Revit wall area the model did not mark: {:.1f}%".format(100 * plan.get("added", 0)))
    if plan.get("furniture"):
        cnt = {}
        for fu in plan["furniture"]:
            cnt[fu["type"]] = cnt.get(fu["type"], 0) + 1
        print("  furniture/fixtures:", ", ".join("{} {}".format(v, k) for k, v in sorted(cnt.items())))
    lv = plan.get("levels", {})
    if plan["stairs"] or lv.get("plinth"):
        print("  plinth (floor above ground): {:.3f} m  [{}]".format(lv.get("plinth", 0), lv.get("plinth_source", "")))
    for st in plan["stairs"]:
        print("  {} stair {} ({}): {} risers x {:.0f} mm, tread {:.0f} mm, width {:.2f} m, run {:.2f} m, "
              "{:+.2f} -> {:+.2f} m".format(st["kind"], st["id"], st["shape"], st["risers"], st["riser"] * 1000,
                                           st["tread"] * 1000, st["width"], st["run"], st["base_z"], st["top_z"]))
        print("      from: " + "; ".join("{} {}".format(k, v) for k, v in st["sources"].items()))
        for wn in st["warnings"]:
            print("      CHECK: " + wn)
    th = sorted({w["thickness"] for w in plan["walls"]})
    print("  wall thicknesses (m):", th)


# ----------------------------------------------------------------------------- run
def ocr_full_res(img, original=None):
    """OCR on the full-resolution plan (room sizes / dimensions are tiny after the 1280 px resize),
    token positions mapped back to the inference image."""
    if original is None or original.shape[:2] == img.shape[:2]:
        return ocr_tokens(img)
    f = img.shape[1] / original.shape[1]
    big = original
    if max(big.shape[:2]) > 4000:                  # keep OCR fast on huge scans
        k = 4000 / max(big.shape[:2])
        big = cv2.resize(big, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        f = img.shape[1] / big.shape[1]
    toks = ocr_tokens(big)
    for t in toks:
        t["x"] *= f
        t["y"] *= f
    return toks


def dimension_line_scale(toks, original, img_w):
    """Each written dimension sits next to its dimension line: measure that line on the drawing, at any angle
    (21.34 along the top, 18.29 along a slanted side ...). The lengths vote for one scale.
    Returns (metres per inference px, number agreeing, details) or (None, 0, details)."""
    if original is None:
        return None, 0, []
    f = img_w / original.shape[1]                     # inference px per original px
    g = original if original.ndim == 2 else cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    ink = (g < 140).astype(np.uint8)
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    thin = (ink & (1 - cv2.dilate(thick, np.ones((3, 3), np.uint8)))) * 255   # dimension lines are thin
    segs = cv2.HoughLinesP(thin, 1, np.pi / 720, threshold=30, minLineLength=25, maxLineGap=4)
    if segs is None:
        return None, 0, []
    segs = segs.reshape(-1, 4).astype(float)
    nums = [t for t in toks if t["kind"] == "num"]
    if not nums:
        return None, 0, []
    unit = _unit_factor([t["value"] for t in nums])
    cands = []
    for t in nums:
        val = t["value"] * unit
        if not (0.3 <= val <= 200) or re.match(r"^\s*[.,]", t.get("raw", "")):
            continue                                       # '.29m' = a dimension OCR cut in half
        cx, cy = t["x"] / f, t["y"] / f
        h = max(t.get("h", 10.0) / f, 6.0)
        best = None
        for x0, y0, x1, y1 in segs:
            d = np.array([x1 - x0, y1 - y0]); L = np.linalg.norm(d)
            if L < 3 * h:
                continue
            d /= L
            nrm = np.array([-d[1], d[0]])
            rel = np.array([cx - x0, cy - y0])
            perp = abs(rel @ nrm)
            if perp > 2.5 * h:
                continue
            # the whole straight line through this piece: merge collinear pieces (text often breaks the line)
            ang = np.arctan2(d[1], d[0])
            same = []
            for q in segs:
                e = np.array([q[2] - q[0], q[3] - q[1]]); M = np.linalg.norm(e)
                if M < 1e-6:
                    continue
                if abs(np.sin(np.arctan2(e[1], e[0]) - ang)) > 0.02:
                    continue
                if abs(np.array([q[0] - x0, q[1] - y0]) @ nrm) > 2.5 or abs(np.array([q[2] - x0, q[3] - y0]) @ nrm) > 2.5:
                    continue
                same.append(q)
            iv = sorted(tuple(sorted((np.array([q[0] - x0, q[1] - y0]) @ d, np.array([q[2] - x0, q[3] - y0]) @ d)))
                        for q in same)
            # merge overlapping pieces; gaps up to the text size are the text breaking the line
            tc = rel @ d
            lo = hi = None
            runs = [list(iv[0])]
            for u0, u1 in iv[1:]:
                if u0 <= runs[-1][1] + 4 * h:
                    runs[-1][1] = max(runs[-1][1], u1)
                else:
                    runs.append([u0, u1])
            for r0, r1 in runs:
                if r0 - h <= tc <= r1 + h:
                    lo, hi = r0, r1
            if lo is None:
                continue
            # a chain (4.05 | 7.89 | 4.06) is one straight line: cut it at the ticks / extension lines crossing it
            # and keep the piece the number belongs to
            p0 = np.array([x0, y0])
            Hg, Wg = g.shape

            def ink_at(q):
                x_, y_ = int(round(q[0])), int(round(q[1]))
                return 0 <= x_ < Wg and 0 <= y_ < Hg and g[y_, x_] < 140

            def crossing(u):
                c_ = p0 + d * u
                return sum(ink_at(c_ + nrm * o) for o in (-7, -6, -5, 5, 6, 7)) >= 4
            cuts = [u for u in np.arange(lo + 3, hi - 3, 1.0) if crossing(u)]
            if cuts:
                groups_ = np.split(np.array(cuts), np.where(np.diff(cuts) > 3)[0] + 1)
                marks = [lo] + [float(gq.mean()) for gq in groups_] + [hi]
                for m0, m1 in zip(marks[:-1], marks[1:]):
                    if m0 <= tc <= m1:
                        lo, hi = m0, m1
                        break
            # filled arrowheads were removed with the thick strokes: walk on to the arrow tips
            for sgn in (-1, 1):
                end = hi if sgn > 0 else lo
                step = 0
                while step < 30 and any(ink_at(p0 + d * (end + sgn * (step + 1)) + nrm * o) for o in (-1, 0, 1)) \
                        and not crossing(end + sgn * (step + 1)):
                    step += 1
                if sgn > 0:
                    hi = end + step
                else:
                    lo = end - step
            length = hi - lo
            if length < 3 * h or not (lo + 0.15 * length <= tc <= hi - 0.15 * length):
                continue                                   # the number is written at the middle of its line
            if best is None or perp < best[0]:
                best = (perp, length)
        if best:
            cands.append((val / best[1] / f, t.get("raw", t["text"]), val, best[1]))
    if len(cands) < 3:
        return None, 0, cands
    sc = np.array([c[0] for c in cands])
    if len(cands) >= 3:
        med = np.median(sc)
        cands = [c for c in cands if 1 / 1.6 <= c[0] / med <= 1.6]   # drop misreads (wrong number for a line)
        sc = np.array([c[0] for c in cands])
    # each measured line votes with its length: a few pixels of error matter little over a long overall
    # dimension and a lot over a short chain piece (and overall dimensions are the ones architects check)
    ln = np.array([float(c[3]) for c in cands])
    support = [ln[np.abs(sc / x - 1) < 0.04].sum() for x in sc]
    i = int(np.argmax(support))
    inn = np.abs(sc / sc[i] - 1) < 0.04
    group, glen = sc[inn], ln[inn]
    if len(group) < 3:
        return None, len(group), cands
    o = np.argsort(group)
    cw = np.cumsum(glen[o])
    s_ = float(group[o][np.searchsorted(cw, cw[-1] / 2)])            # length-weighted median
    # a second strong group that disagrees: the drawing's own dimensions contradict each other
    rest = ~inn & (np.abs(sc / s_ - 1) > 0.10)
    if rest.sum() >= 3:
        sup2 = [ln[rest & (np.abs(sc / x - 1) < 0.04)].sum() if r else 0 for x, r in zip(sc, rest)]
        j = int(np.argmax(sup2))
        grp2 = rest & (np.abs(sc / sc[j] - 1) < 0.04)
        if grp2.sum() >= 3 and ln[grp2].sum() >= 0.3 * glen.sum():
            used = sorted({c[1] for c, k in zip(cands, inn) if k}, key=lambda t: -float(re.sub(r"[^0-9.]", "", t) or 0))
            other = sorted({c[1] for c, k in zip(cands, grp2) if k}, key=lambda t: -float(re.sub(r"[^0-9.]", "", t) or 0))
            print("  CHECK: the drawing's dimensions contradict each other: the {} lines give one scale, the {} "
                  "lines one {:.0f}% different. Used the first group (longer lines); check the drawing.".format(
                      "/".join(used[:4]), "/".join(other[:4]), abs(float(np.median(sc[grp2])) / s_ - 1) * 100))
    return s_, len(group), cands


def uniform_sol(v, s, source, report=()):
    """One scale for the whole sheet (no per-grid corrections)."""
    gx = sorted({sg["c"] for sg in v["walls"] if sg["o"] == "v"}) or [0.0, 1.0]
    gy = sorted({sg["c"] for sg in v["walls"] if sg["o"] == "h"}) or [0.0, 1.0]
    rep = [dict(r, status="superseded") if "written_m" in r else r for r in report]
    return {"scale_m_per_px": s, "source": source, "report": rep,
            "axes": {"x": {"px": gx, "m": [(g - gx[0]) * s for g in gx], "n_dims": 0},
                     "y": {"px": gy, "m": [(g - gy[0]) * s for g in gy], "n_dims": 0}}}


def room_mask_scale(room, icon, toks, s):
    """Written room sizes vs the floor-plan model's own room regions (clear area, any angle, no closed walls
    needed). Returns (factor, rooms used) or (None, n)."""
    block = np.isin(icon, (DOOR, WIN)) | np.isin(room, (0, 1, WALL))
    labs = {}
    for c in np.unique(room):
        if c in (0, 1, WALL):
            continue
        n, lab = cv2.connectedComponents(((room == c) & ~block).astype(np.uint8), connectivity=4)
        labs[c] = (lab, np.bincount(lab.ravel()))
    H, W = room.shape
    ks = []
    for t in toks:
        if t["kind"] != "size":
            continue
        x, y = int(np.clip(round(t["x"]), 0, W - 1)), int(np.clip(round(t["y"]), 0, H - 1))
        win = room[max(0, y - 6):y + 7, max(0, x - 6):x + 7].ravel()
        win = win[~np.isin(win, (0, 1, WALL))]
        if not win.size:
            continue
        c = int(np.bincount(win).argmax())
        lab, cnt = labs[c]
        ys, xs = np.nonzero(lab[max(0, y - 6):y + 7, max(0, x - 6):x + 7])
        if not len(ys):
            continue
        k_id = int(np.bincount(lab[max(0, y - 6):y + 7, max(0, x - 6):x + 7][ys, xs]).argmax())
        area_m2 = cnt[k_id] * s * s
        a, b = t["value"]
        if area_m2 > 0:
            ks.append(np.sqrt(a * b / area_m2))
    if len(ks) < 2:
        return None, len(ks)
    k = float(np.median(ks))
    agree = np.mean([abs(x_ / k - 1) < 0.12 for x_ in ks])
    return (k, int(sum(abs(x_ / k - 1) < 0.12 for x_ in ks))) if agree >= 0.5 else (None, len(ks))


def room_size_scale(plan, toks):
    """Written room sizes ('3.66 m x 4.88 m') vs the drawn room areas -> scale correction factor.
    Works for rooms at any angle. Returns (factor, rooms used) or (None, n) when they don't agree."""
    from shapely.geometry import Point, Polygon
    mx, my = make_mapper(plan["mapping"], "x"), make_mapper(plan["mapping"], "y")
    th = float(np.median([w["thickness"] for w in plan["walls"]])) if plan["walls"] else 0.2
    rooms = [(Polygon(r["polygon"]).buffer(0), r) for r in plan["rooms"]]
    ks = []
    for t in toks:
        if t["kind"] != "size":
            continue
        pt = Point(float(mx(t["x"])), float(my(t["y"])))
        inside = [(p.area, p) for p, r in rooms if p.area > 0 and p.contains(pt)]
        if not inside:
            continue
        area = min(inside, key=lambda q: q[0])[0]
        a, b = t["value"]
        ks.append(np.sqrt((a + th) * (b + th) / area))      # room polygons follow wall centre-lines
    if len(ks) < 2:
        return None, len(ks)
    k = float(np.median(ks))
    agree = np.mean([abs(x / k - 1) < 0.1 for x in ks])
    return (k, len(ks)) if agree >= 0.6 else (None, len(ks))


def main(img=None, room=None, icon=None, original=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    if room is None:
        assert IMAGE, "Set IMAGE at the top of the cell to a floor-plan URL or file path"
        img, room, icon = predict(IMAGE)
        original = LAST_ORIGINAL
    _lap()
    v = vectorise(room, icon, original if original is not None else img)
    _lap("walls")
    toks = ocr_full_res(img, original)
    _lap("OCR")
    print("OCR: {} dimension numbers, {} room sizes, {} labels".format(
        sum(t["kind"] == "num" for t in toks), sum(t["kind"] == "size" for t in toks),
        sum(t["kind"] == "label" for t in toks)))
    gx = sorted({round(sg["c"], 2) for sg in v["walls"] if sg["o"] == "v"})
    gy = sorted({round(sg["c"], 2) for sg in v["walls"] if sg["o"] == "h"})
    ys_, xs_ = np.where(v["full"])
    sol = None if (METERS_PER_PIXEL or BUILDING_WIDTH_M) else solve(
        gx, gy, (xs_.min(), ys_.min(), xs_.max(), ys_.max()), toks, struct=v["full"], segs=v["walls"], T=v["T"])
    if sol is None and BUILDING_WIDTH_M:
        # overall width = the extent of ALL the model's walls (angled and curved included); the grid lines
        # come from straight walls only, which on an angled / round building span a fraction of it
        xs_w = np.nonzero((v["model_wall"] | v["full"]).any(0))[0]
        span = float(xs_w.max() - xs_w.min() + 1) if len(xs_w) else float(gx[-1] - gx[0])
        s = BUILDING_WIDTH_M / max(span, 1.0)
        sol = {"scale_m_per_px": s, "axes": {"x": {"px": gx, "m": [(g - gx[0]) * s for g in gx], "n_dims": 0},
                                             "y": {"px": gy, "m": [(g - gy[0]) * s for g in gy], "n_dims": 0}},
               "report": [], "fallback": True}
    plan = build_plan(v, sol, toks, room)
    # every dimension measured on its own dimension line (any angle): if they agree with each other but not
    # with the solved scale, the solver matched dimensions to the wrong walls -> use theirs
    sv, n_dl, dl = dimension_line_scale(toks, original, img.shape[1])
    dl_ok = sv is not None
    if dl_ok and abs(plan["mapping"]["scale_m_per_px"] / sv - 1) > 0.04 and not METERS_PER_PIXEL and not BUILDING_WIDTH_M:
        print("  scale check: {} dimension lines agree on a scale {:+.0f}% from the solved one -> corrected".format(
            n_dl, 100 * (sv / plan["mapping"]["scale_m_per_px"] - 1)))
        sol = uniform_sol(v, sv, "dimension lines measured on the drawing ({} agree)".format(n_dl),
                          (sol or {}).get("report", []))
        plan = build_plan(v, sol, toks, room)
    elif not dl_ok and dl:
        # the drawing is not to scale (its dimensions contradict each other). Keep the solved scale only if it
        # is believable; otherwise use the longest overall dimension, which fixes the building size
        sc = [c[0] for c in dl]
        spread = 100 * (max(sc) / min(sc) - 1)
        tm = float(np.median([sg["t"] for sg in v["walls"]])) * plan["mapping"]["scale_m_per_px"]
        n_solved = plan["precision"]["dimensions_exact"]
        print("  scale check: the plan's dimensions disagree by up to {:.0f}% - the drawing is not to scale".format(spread))
        if (tm < 0.08 or tm > 0.6 or n_solved < 3) and not METERS_PER_PIXEL and not BUILDING_WIDTH_M:
            longest = max(dl, key=lambda c: c[2])
            print("  scale check: using the longest dimension ({} m) for the building size".format(longest[2]))
            sol = uniform_sol(v, longest[0], "longest written dimension {} m (dimensions disagree by up to {:.0f}%)".format(
                longest[2], spread), (sol or {}).get("report", []))
            plan = build_plan(v, sol, toks, room)
        dl_ok = True                                       # do not let room sizes override this
    # written room sizes vs drawn room areas: if they disagree with the scale the dimensions gave (e.g. only a
    # couple of small dimensions were read and matched to the wrong walls), trust the rooms (two passes,
    # because wall-thickness snapping depends on the scale)
    for _ in range(0 if dl_ok else 2):
        k, n_rooms = room_mask_scale(room, icon, toks, plan["mapping"]["scale_m_per_px"])
        if k is None:
            k, n_rooms = room_size_scale(plan, toks)
        if k is None or abs(k - 1) <= 0.03 or METERS_PER_PIXEL or BUILDING_WIDTH_M:
            break
        s_new = plan["mapping"]["scale_m_per_px"] * k
        print("  scale check: {} room-size labels say the scale is off by {:+.0f}% -> corrected".format(
            n_rooms, 100 * (k - 1)))
        sol = uniform_sol(v, s_new, "room sizes written on the plan ({} rooms)".format(n_rooms),
                          (sol or {}).get("report", []))
        plan = build_plan(v, sol, toks, room)
    _lap("scale + plan")
    plan["stairs"], plan["levels"] = build_stairs(v, toks, room, plan, original)
    _lap("stairs")
    if "fill_floor" in ASSIST:
        fill_floor_gaps(plan, v, room)
    plan["floor"]["holes"] = open_ground(plan)
    plan["coverage"] = round(v["coverage"], 4)
    plan["added"] = round(v.get("added", 0.0), 4)
    if MAKE_FURNITURE:
        # search the building (walls' extent + a margin), not the title block, legend and empty paper
        ysw, xsw = np.nonzero(v["model_wall"] | v["full"])
        roi = None
        if len(xsw):
            pad = 0.06 * max(xsw.max() - xsw.min(), ysw.max() - ysw.min())
            roi = (xsw.min() - pad, ysw.min() - pad, xsw.max() + pad, ysw.max() + pad)
        _lap("floor + ground")
        items = icon_fixtures(icon, v["T"]) + detector_furniture(img, plan["mapping"]["scale_m_per_px"], roi=roi)
        _lap("furniture")
        dropped = 0
        if "furniture_filter" in ASSIST:
            items, dropped = filter_by_room(items, room, v["T"])
        if dropped:
            print("  furniture: {} detections rejected by room check (wrong room for the object)".format(dropped))
        plan["furniture"] = build_furniture(items, plan)
        from shapely.geometry import Point as _Pt, Polygon as _Pg
        fp_ = _Pg(plan["floor"]["polygon"]).buffer(0.3)
        inside_ = [fu for fu in plan["furniture"] if "furniture_filter" not in ASSIST or fp_.contains(_Pt(*fu["center"]))]
        if len(inside_) < len(plan["furniture"]):
            print("  furniture: {} items outside the building dropped (title block / legend / notes)".format(
                len(plan["furniture"]) - len(inside_)))
        plan["furniture"] = inside_
        for k_, fu in enumerate(plan["furniture"]):
            fu["id"] = k_
        dt_ = assign_door_types(plan)
        if dt_:
            print("  door kinds (detector symbol on each door): " + ", ".join(
                "{} {}".format(k_.replace("_", " "), n_) for k_, n_ in sorted(dt_.items())))
    else:
        plan["furniture"] = []
    _lap("furniture")
    jp = os.path.join(OUT_DIR, "plan.json")
    json.dump(plan, open(jp, "w"), indent=1)
    fmesh = furniture_meshes(plan["furniture"]) if plan["furniture"] else {}
    scene = build_glb(plan, os.path.join(OUT_DIR, "model.glb"), extra=fmesh)
    faithful = build_faithful(v, icon, plan["mapping"], os.path.join(OUT_DIR, "model_faithful.glb"), extra=fmesh)
    try:
        build_ifc(plan, os.path.join(OUT_DIR, "model.ifc"))
    except Exception as e:
        print("IFC export failed (plan.json / GLB are fine):", type(e).__name__, e)
    _lap("3D + IFC export")
    print_report(plan)
    previews(img, v, plan, sol, scene, faithful, OUT_DIR)
    _lap("preview")
    print("\ntiming: " + " · ".join("{} {:.1f} s".format(k, t) for k, t in TIMES.items()) +
          " · total {:.0f} s".format(sum(TIMES.values())))
    print("\nfiles in", OUT_DIR, ":", ", ".join(sorted(os.listdir(OUT_DIR))))
    print("Next: download plan.json -> run build_in_revit.py inside Revit (pyRevit / RevitPythonShell).")
    return plan


if not os.environ.get("P3D_NO_MAIN"):
    plan = main()
