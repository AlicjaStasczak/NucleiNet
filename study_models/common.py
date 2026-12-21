import os, re, json, random
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

ROOT = "/home/astasczak/UNET_GPU/pytorch-nested-unet/UNET_watershed/OSTATECZNY_DO_PUBLIKACJI"
PROJ = os.path.join(ROOT, "MODEL_COMPARISON")
TRAIN_IMG = os.path.join(ROOT, "TRAIN_IMAGES_PNG_GRAY")
TRAIN_MSK = os.path.join(ROOT, "TRAIN_MASKS_ALL")
TEST_IMG = os.path.join(ROOT, "TEST_IMAGES_PNG_GRAY")
TEST_MSK = os.path.join(ROOT, "TEST_MASK_PNG")
SEED = 42
TAG = os.environ.get("PRED_SUFFIX", "")
RESULTS = os.path.join(PROJ, "results" + TAG)
VAL_FRAC = 0.1
STRUCT8 = np.ones((3, 3), bool)


_MASK_INDEX = {}


def _mask_index(msk_dir):
    if msk_dir not in _MASK_INDEX:
        d = {}
        for f in sorted(os.listdir(msk_dir)):
            st, ext = os.path.splitext(f)
            if ext.lower() in (".png", ".tif", ".tiff") and (st not in d or ext.lower() == ".png"):
                d[st] = f
        _MASK_INDEX[msk_dir] = d
    return _MASK_INDEX[msk_dir]


def mask_path(msk_dir, img_name):
    return os.path.join(msk_dir, _mask_index(msk_dir)[os.path.splitext(img_name)[0]])


def list_pairs(img_dir, msk_dir):
    idx = _mask_index(msk_dir)
    return sorted(f for f in os.listdir(img_dir)
                  if f.lower().endswith(".png") and os.path.splitext(f)[0] in idx)


def train_val_split():
    names = list_pairs(TRAIN_IMG, TRAIN_MSK)
    rng = random.Random(SEED)
    rng.shuffle(names)
    nv = int(round(len(names) * VAL_FRAC))
    return sorted(names[nv:]), sorted(names[:nv])


def test_names():
    return list_pairs(TEST_IMG, TEST_MSK)


def subset_of(name):
    b = os.path.splitext(name)[0]
    if re.fullmatch(r"[0-9a-f]{64}", b):
        return "DSB2018"
    b = re.sub(r"[\s_\-]*(\[.*\])?[\s_\-]*\d*$", "", b)
    b = re.sub(r"[_\-\s]+\d+$", "", b)
    return b if b else "other"


def read_gray(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(path)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
    return im


def normalize(im):
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, (1, 99.8))
    return np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def read_mask(path):
    return read_gray(path) > 127


def label_mask(m):
    return ndi.label(m, structure=STRUCT8)[0].astype(np.int32)


def make_targets(lab, kinds, sigma=2.0):
    out = {}
    fg = lab > 0
    out["mask"] = fg.astype(np.float32)
    n = int(lab.max())
    idx = np.arange(1, n + 1)
    if "3class" in kinds:
        inner = ndi.binary_erosion(fg, iterations=2, border_value=1)
        t = np.zeros(lab.shape, np.int64)
        t[fg] = 2
        t[inner] = 1
        out["3class"] = t
    need_dist = any(k in kinds for k in ("dist", "sdf"))
    if need_dist:
        d = ndi.distance_transform_edt(fg).astype(np.float32)
        if n:
            mx = np.zeros(n + 1, np.float32)
            mx[1:] = ndi.maximum(d, lab, idx)
            dn = d / np.maximum(mx[lab], 1e-6)
        else:
            dn = d
        dn[~fg] = 0
        out["dist"] = dn
        if "sdf" in kinds:
            db = ndi.distance_transform_edt(~fg).astype(np.float32)
            out["sdf"] = np.where(fg, dn, -np.clip(db / 8.0, 0, 1)).astype(np.float32)
    if any(k in kinds for k in ("center", "density", "hv")):
        if n:
            com = np.array(ndi.center_of_mass(fg, lab, idx)).reshape(-1, 2)
        else:
            com = np.zeros((0, 2))
        if "center" in kinds or "density" in kinds:
            delta = np.zeros(lab.shape, np.float32)
            rr = np.clip(np.round(com[:, 0]).astype(int), 0, lab.shape[0] - 1)
            cc = np.clip(np.round(com[:, 1]).astype(int), 0, lab.shape[1] - 1)
            np.add.at(delta, (rr, cc), 1.0)
            g = ndi.gaussian_filter(delta, sigma, mode="constant")
            if "density" in kinds:
                out["density"] = g.astype(np.float32)
            if "center" in kinds:
                out["center"] = np.clip(g * (2 * np.pi * sigma ** 2), 0, 1).astype(np.float32)
        if "hv" in kinds:
            yy, xx = np.mgrid[: lab.shape[0], : lab.shape[1]].astype(np.float32)
            cy = np.zeros(n + 1, np.float32); cx = np.zeros(n + 1, np.float32)
            if n:
                cy[1:] = com[:, 0]; cx[1:] = com[:, 1]
            h = np.where(fg, xx - cx[lab], 0).astype(np.float32)
            v = np.where(fg, yy - cy[lab], 0).astype(np.float32)
            if n:
                mh = np.zeros(n + 1, np.float32); mv = np.zeros(n + 1, np.float32)
                mh[1:] = ndi.maximum(np.abs(h), lab, idx); mv[1:] = ndi.maximum(np.abs(v), lab, idx)
                h = h / np.maximum(mh[lab], 1); v = v / np.maximum(mv[lab], 1)
            out["hv"] = np.stack([h, v]).astype(np.float32)
    return out


def _finish(lab, fg=None, min_area=8):
    if fg is not None:
        rest = fg & (lab == 0)
        if rest.any():
            rl, rn = ndi.label(rest, structure=STRUCT8)
            lab = np.where(rest, rl + lab.max(), lab)
    if lab.max() == 0:
        return lab.astype(np.int32)
    areas = np.bincount(lab.ravel())
    small = areas < min_area
    small[0] = False
    lab[small[lab]] = 0
    from skimage.segmentation import relabel_sequential
    return relabel_sequential(lab)[0].astype(np.int32)


def pp_3class(p_int, p_bnd, t_fg=0.5, t_seed=0.5, min_area=8):
    fg = (p_int + p_bnd) > t_fg
    fg = ndi.binary_fill_holes(fg)
    seeds = ndi.label((p_int > t_seed) & fg, structure=STRUCT8)[0]
    lab = watershed(-p_int, seeds, mask=fg)
    return _finish(lab, fg, min_area)


def pp_markers(p_mask, dist, center, t_fg=0.5, t_c=0.3, min_dist=3, min_area=8, k=None):
    fg = ndi.binary_fill_holes(p_mask > t_fg)
    if k is None:
        pk = peak_local_max(center, min_distance=min_dist, threshold_abs=t_c,
                            labels=fg.astype(np.int32), exclude_border=False)
    else:
        pk = peak_local_max(center, min_distance=min_dist, threshold_abs=0.05,
                            labels=fg.astype(np.int32), exclude_border=False)
        if len(pk):
            v = center[pk[:, 0], pk[:, 1]]
            strong = v >= t_c
            order = np.argsort(-v)
            kk = max(int(k), int(strong.sum() * 0.5))
            pk = pk[order[:kk]]
    seeds = np.zeros(fg.shape, np.int32)
    if len(pk):
        seeds[pk[:, 0], pk[:, 1]] = np.arange(1, len(pk) + 1)
    lab = watershed(-(dist + 0.5 * center), seeds, mask=fg)
    return _finish(lab, fg, min_area)


def pp_sdf(p_mask, sdf, t_fg=0.5, t_seed=0.4, min_area=8):
    fg = ndi.binary_fill_holes((p_mask > t_fg) | (sdf > 0.0))
    seeds = ndi.label((sdf > t_seed) & fg, structure=STRUCT8)[0]
    lab = watershed(-sdf, seeds, mask=fg)
    return _finish(lab, fg, min_area)


def pp_hover(p_mask, h, v, t_fg=0.5, t_m=0.4, min_area=8):
    fg = ndi.binary_fill_holes(p_mask > t_fg)
    def nrm(x):
        x = x - x.min(); return x / max(x.max(), 1e-6)
    sh = nrm(np.abs(cv2.Sobel(h.astype(np.float32), cv2.CV_32F, 1, 0, ksize=5)))
    sv = nrm(np.abs(cv2.Sobel(v.astype(np.float32), cv2.CV_32F, 0, 1, ksize=5)))
    energy = np.maximum(sh, sv) * fg
    marker = fg & (energy < t_m)
    marker = ndi.binary_opening(marker, iterations=1)
    seeds = ndi.label(marker, structure=STRUCT8)[0]
    dist = (1.0 - energy) * fg
    lab = watershed(-ndi.gaussian_filter(dist, 1), seeds, mask=fg)
    return _finish(lab, fg, min_area)


IOU_THRS = np.arange(0.5, 1.0, 0.05)


def _contingency(gt, pr):
    ng, npd = int(gt.max()), int(pr.max())
    c = np.bincount(gt.ravel().astype(np.int64) * (npd + 1) + pr.ravel(),
                    minlength=(ng + 1) * (npd + 1)).reshape(ng + 1, npd + 1)
    return c


def image_metrics(gt, pr):
    gt = gt.astype(np.int64); pr = pr.astype(np.int64)
    m = {}
    g, p = gt > 0, pr > 0
    tp = float((g & p).sum()); fp = float((~g & p).sum()); fn = float((g & ~p).sum())
    tn = float(g.size) - tp - fp - fn
    m["pix_dice"] = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
    m["pix_iou"] = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    m["pix_precision"] = tp / (tp + fp) if (tp + fp) else 1.0
    m["pix_recall"] = tp / (tp + fn) if (tp + fn) else 1.0
    m["pix_accuracy"] = (tp + tn) / g.size
    ng, npd = int(gt.max()), int(pr.max())
    m["n_gt"], m["n_pred"] = ng, npd
    c = _contingency(gt, pr)
    inter = c[1:, 1:].astype(np.float64)
    ag = c[1:, :].sum(1).astype(np.float64)
    ap = c[:, 1:].sum(0).astype(np.float64)
    union = ag[:, None] + ap[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    aps = []
    for t in IOU_THRS:
        match = iou > t
        tpi = int(match.any(1).sum()) if ng and npd else 0
        fpi, fni = npd - tpi, ng - tpi
        d = tpi + fpi + fni
        aps.append(tpi / d if d else 1.0)
        if abs(t - 0.5) < 1e-9:
            m["inst_tp50"], m["inst_fp50"], m["inst_fn50"] = tpi, fpi, fni
            m["inst_precision50"] = tpi / npd if npd else (1.0 if ng == 0 else 0.0)
            m["inst_recall50"] = tpi / ng if ng else 1.0
            m["inst_f1_50"] = 2 * tpi / (2 * tpi + fpi + fni) if (2 * tpi + fpi + fni) else 1.0
            mi = iou[match] if ng and npd else np.array([])
            m["SQ"] = float(mi.mean()) if mi.size else 0.0
            m["RQ"] = m["inst_f1_50"]
            m["PQ"] = m["SQ"] * m["RQ"]
    m["AP50_dsb"] = aps[0]; m["AP75_dsb"] = aps[5]
    m["mAP_dsb_50_95"] = float(np.mean(aps))
    if ng and npd:
        j = iou.argmax(1)
        C = inter[np.arange(ng), j].sum()
        U = union[np.arange(ng), j].sum()
        hit = iou[np.arange(ng), j] > 0
        U = union[np.arange(ng)[hit], j[hit]].sum() + ag[~hit].sum()
        used = np.zeros(npd, bool); used[j[hit]] = True
        U += ap[~used].sum()
        m["AJI"] = C / U if U else 0.0
    else:
        m["AJI"] = 1.0 if ng == npd == 0 else 0.0
    if ng and npd:
        frac_g = inter / np.maximum(ag[:, None], 1)
        cover = (frac_g >= 0.5)
        cs = cover.sum(0)
        m["merged_gt_frac"] = float(cs[cs >= 2].sum()) / ng
        m["split_gt_frac"] = float(((frac_g >= 0.2).sum(1) >= 2).sum()) / ng
    else:
        m["merged_gt_frac"] = 0.0; m["split_gt_frac"] = 0.0
    return m


def save_labels(path, lab):
    lab = lab.astype(np.uint16 if lab.max() < 65535 else np.uint32)
    if lab.dtype == np.uint16:
        cv2.imwrite(path, lab)
    else:
        np.save(path.replace(".png", ".npy"), lab)


def load_labels(path):
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.int32)
    return np.load(path.replace(".png", ".npy")).astype(np.int32)


TARGET_RADIUS = 8.0
RADIUS_OK = (4.0, 16.0)


def estimate_radius(fg):
    fg = ndi.binary_fill_holes(fg)
    lab, n = ndi.label(fg, structure=STRUCT8)
    if n == 0:
        return None
    e = ndi.distance_transform_edt(fg)
    mx = ndi.maximum(e, lab, np.arange(1, n + 1))
    area = np.bincount(lab.ravel())[1:]
    mx = np.asarray(mx)[area >= 8]
    return float(np.median(mx)) if mx.size else None


def adaptive_scale(r):
    if r is None or RADIUS_OK[0] <= r <= RADIUS_OK[1]:
        return 1.0
    return float(np.clip(TARGET_RADIUS / r, 0.1, 2.5))


SCALES = (2.0, 1.0, 0.5, 0.25, 0.125)
NATIVE_BONUS = float(os.environ.get("NATIVE_BONUS", 0.0))


def candidate_scales(shape):
    if os.environ.get("FIXED_NATIVE_SCALE") == "1":
        return [1.0]
    return [s for s in SCALES if (s <= 1.0 or max(shape) <= 1024) and min(shape) * s >= 48]


def pick_scale(radii):
    best, bd = 1.0, 1e9
    for s, r in radii.items():
        if r is None:
            continue
        d = abs(np.log(r / TARGET_RADIUS)) + (NATIVE_BONUS if s != 1.0 else 0.0)
        if d < bd:
            best, bd = s, d
    return best
