import os, json, glob
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_DIR, W_DIR = os.path.join(HERE, "configs"), os.path.join(HERE, "weights")

from . import common as C

ORDER = ["marker_unet", "unet_3class", "hover_unet", "sdf_unet", "countcons_unet", "unetpp_3class",
         "deeplabv3p_3class", "stardist", "ensemble_3class", "novel_fusion"]
SHORT_NAMES = {
    "marker_unet": "Marker U-Net (novel; best IoU / cell delineation)",
    "unet_3class": "U-Net 3-class (best counting accuracy)",
    "hover_unet": "HoVer-style U-Net",
    "sdf_unet": "SDF U-Net (novel)",
    "countcons_unet": "Count-consistent U-Net (novel)",
    "unetpp_3class": "U-Net++ 3-class",
    "deeplabv3p_3class": "DeepLabV3+ 3-class",
    "stardist": "StarDist 2D",
    "ensemble_3class": "Standard ensemble + TTA (slow)",
    "novel_fusion": "Novel fusion + TTA (slow)",
}


def postprocess(fam, mp, prm):
    if fam == "3class":
        return C.pp_3class(mp["p_int"], mp["p_bnd"], **prm)
    if fam == "markers":
        return C.pp_markers(mp["p_mask"], mp["dist"], mp["center"], **prm)
    if fam == "countcons":
        k = int(round(float(mp["density"].sum())))
        return C.pp_markers(mp["p_mask"], mp["dist"], mp["center"], k=k, **prm)
    if fam == "fusion":
        k = int(round(float(mp["density"].sum())))
        land = 0.5 * (mp["dist"] + np.clip(mp["sdf"], 0, 1))
        return C.pp_markers(mp["p_mask"], land, mp["center"], k=k, **prm)
    if fam == "sdf":
        return C.pp_sdf(mp["p_mask"], mp["sdf"], **prm)
    if fam == "hover":
        return C.pp_hover(mp["p_mask"], mp["h"], mp["v"], **prm)
    raise ValueError(fam)


class TorchPredictor:
    def __init__(self, cfg, device=None):
        import torch
        from .nets import build
        self.torch = torch
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tta = bool(cfg.get("tta", False)); self.nets = []
        for w in cfg["weights"]:
            net = build(w["arch_id"], weights=None)
            sd = torch.load(os.path.join(W_DIR, w["file"]), map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.float() for k, v in sd.items()})
            self.nets.append(net.to(self.dev).eval())

    def raw(self, im):
        torch = self.torch
        from .nets import heads_to_maps
        H, W = im.shape
        ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
        x = torch.from_numpy(np.pad(im, ((0, ph), (0, pw)), mode="reflect"))[None, None].to(self.dev)
        tfs = [(k, f) for k in range(4) for f in (False, True)] if self.tta else [(0, False)]
        acc, cnt = {}, {}
        with torch.no_grad():
            for net in self.nets:
                for k, f in tfs:
                    xi = torch.rot90(x, k, (2, 3)); xi = torch.flip(xi, (3,)) if f else xi
                    if self.dev.type == "cuda":
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            out = net(xi)
                    else:
                        out = net(xi)
                    for key, v in heads_to_maps(out).items():
                        v = v[:, None]
                        v = torch.flip(v, (3,)) if f else v
                        v = torch.rot90(v, -k, (2, 3))[0, 0].float()
                        acc[key] = acc.get(key, 0) + v; cnt[key] = cnt.get(key, 0) + 1
        return {k: (v / cnt[k])[:H, :W].cpu().numpy() for k, v in acc.items()}

    def __call__(self, im, adaptive=True):
        self.last_scale = 1.0
        if not adaptive:
            return self.raw(im)
        H, W = im.shape; maps, radii = {}, {}
        for s in C.candidate_scales(im.shape):
            ims = im if s == 1.0 else cv2.resize(im, (int(round(W * s)), int(round(H * s))),
                                                 interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            mp = self.raw(ims)
            fg = (mp["p_int"] + mp["p_bnd"]) if "p_int" in mp else mp["p_mask"]
            maps[s] = mp; radii[s] = C.estimate_radius(fg > 0.5)
        s = C.pick_scale(radii); self.last_scale = s
        if s == 1.0:
            return maps[1.0]
        out = {}
        for k, v in maps[s].items():
            u = cv2.resize(v.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            if k == "density":
                u *= float(v.sum()) / max(float(u.sum()), 1e-9)
            out[k] = u
        return out


class StarDistPredictor:
    def __init__(self, cfg):
        from stardist.models import StarDist2D
        self.m = StarDist2D(None, name="stardist", basedir=W_DIR)

    def __call__(self, im, adaptive=True):
        H, W = im.shape; radii, imgs = {}, {}
        scales = C.candidate_scales(im.shape) if adaptive else [1.0]
        for sc in scales:
            ims = im if sc == 1.0 else cv2.resize(im, (int(round(W * sc)), int(round(H * sc))),
                                                  interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            prob, _ = self.m.predict(ims)
            radii[sc] = C.estimate_radius(cv2.resize(prob.astype(np.float32), ims.shape[::-1]) > 0.5); imgs[sc] = ims
        sc = C.pick_scale(radii); self.last_scale = sc
        lab, _ = self.m.predict_instances(imgs[sc])
        if sc != 1.0:
            lab = cv2.resize(lab.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        return lab


class Engine:
    def __init__(self, device=None):
        self.device = device; self.cache = {}
        self.cfgs = {}
        for f in glob.glob(os.path.join(CFG_DIR, "*.json")):
            cfg = json.load(open(f)); self.cfgs[cfg["model_id"]] = cfg

    def available(self):
        ids = []
        for m in ORDER:
            if m not in self.cfgs:
                continue
            if self.cfgs[m]["framework"] == "stardist":
                try:
                    import stardist
                except Exception:
                    continue
            ids.append(m)
        return ids

    def _get(self, mid):
        if mid not in self.cache:
            cfg = self.cfgs[mid]
            self.cache[mid] = StarDistPredictor(cfg) if cfg["framework"] == "stardist" else TorchPredictor(cfg, self.device)
        return self.cache[mid]

    def segment(self, image, mid, adaptive=True):
        if image.ndim == 3:
            image = cv2.cvtColor(image[..., :3].astype(np.float32), cv2.COLOR_RGB2GRAY)
        im = C.normalize(image)
        cfg = self.cfgs[mid]; P = self._get(mid)
        if cfg["framework"] == "stardist":
            lab = P(im, adaptive)
        else:
            mp = P(im, adaptive); lab = postprocess(cfg["family"], mp, cfg["params"])
        lab = lab.astype(np.int32)
        return lab, {"model": mid, "cell_count": int(lab.max()), "inference_scale": float(getattr(P, "last_scale", 1.0))}


def separated_mask(lab):
    from scipy import ndimage as ndi
    lab = lab.astype(np.int32)
    area = np.bincount(lab.ravel()); area[0] = 0
    rank = np.zeros(len(area), np.int64)
    rank[np.argsort(-area, kind="stable")] = np.arange(1, len(area) + 1); rank[0] = 0
    pr = rank[lab]
    hi = ndi.maximum_filter(pr, size=3, mode="constant", cval=0)
    m = (lab > 0) & ~(hi > pr)
    cc, n = ndi.label(m, structure=np.ones((3, 3), bool))
    if n:
        l_of_cc = np.zeros(n + 1, np.int64); sz = np.bincount(cc.ravel(), minlength=n + 1)
        idx = cc.ravel() > 0; l_of_cc[cc.ravel()[idx]] = lab.ravel()[idx]
        order = np.lexsort((-sz[1:], l_of_cc[1:])) + 1
        keep = np.zeros(n + 1, bool); seen = set()
        for c in order:
            if l_of_cc[c] not in seen: keep[c] = True; seen.add(l_of_cc[c])
        m = keep[cc]
    return m.astype(np.uint8) * 255


def overlay(gray_u8, lab):
    from skimage.segmentation import find_boundaries
    rgb = np.dstack([gray_u8] * 3).astype(np.float32) / 255.0
    rng = np.random.RandomState(3)
    cols = rng.uniform(0.25, 1, (int(lab.max()) + 1, 3)); cols[0] = 0
    fg = lab > 0
    rgb[fg] = 0.6 * rgb[fg] + 0.4 * cols[lab[fg]]
    rgb[find_boundaries(lab, mode="inner")] = (1.0, 1.0, 0.0)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def cell_table(lab):
    from skimage.measure import regionprops
    return [{"cell_id": r.label, "area_px": int(r.area), "centroid_y": round(r.centroid[0], 1),
             "centroid_x": round(r.centroid[1], 1), "equivalent_diameter_px": round(r.equivalent_diameter, 2),
             "eccentricity": round(r.eccentricity, 3), "solidity": round(r.solidity, 3)} for r in regionprops(lab)]
