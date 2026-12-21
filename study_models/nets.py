import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

MODEL_SPECS = {
    "unet_3class": ("Unet", {"cls3": 3}, "3class",
                    "U-Net (ResNet-34 encoder), background/interior/boundary + seeded watershed"),
    "unetpp_3class": ("UnetPlusPlus", {"cls3": 3}, "3class",
                      "U-Net++ (nested U-Net, ResNet-34), background/interior/boundary + seeded watershed"),
    "deeplabv3p_3class": ("DeepLabV3Plus", {"cls3": 3}, "3class",
                          "DeepLabV3+ (ResNet-34), background/interior/boundary + seeded watershed"),
    "hover_unet": ("Unet", {"mask": 1, "hv": 2}, "hover",
                   "HoVer-style U-Net: mask + horizontal/vertical centre-offset maps + energy watershed"),
    "sdf_unet": ("Unet", {"mask": 1, "sdf": 1}, "sdf",
                 "Signed-distance-function regression U-Net + level-set seeded watershed (novel)"),
    "marker_unet": ("Unet", {"mask": 1, "dist": 1, "center": 1}, "markers",
                    "Multi-task U-Net: mask + instance-normalised distance + centre heat-map; centre-seeded watershed (novel)"),
    "countcons_unet": ("Unet", {"mask": 1, "dist": 1, "center": 1, "density": 1}, "countcons",
                       "Count-consistent multi-task U-Net: + density head with count-consistency loss; "
                       "number of watershed seeds adapted to integrated density (novel)"),
}


class MultiHead(nn.Module):
    def __init__(self, arch, heads, encoder="resnet34", weights="imagenet"):
        super().__init__()
        self.heads = heads
        n = sum(heads.values())
        self.net = getattr(smp, arch)(encoder_name=encoder, encoder_weights=weights,
                                      in_channels=1, classes=n)

    def forward(self, x):
        y = self.net(x)
        out, i = {}, 0
        for k, c in self.heads.items():
            out[k] = y[:, i:i + c]; i += c
        return out


def build(name, weights="imagenet"):
    arch, heads, _, _ = MODEL_SPECS[name]
    return MultiHead(arch, heads, weights=weights)


def dice_loss(logit, target, eps=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * target).sum((1, 2, 3)) + eps
    den = (p + target).sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


CLS_W = torch.tensor([1.0, 1.0, 3.0])


def compute_loss(out, t):
    L = {}
    fgw = 1.0 + t["mask"]
    if "cls3" in out:
        L["ce"] = F.cross_entropy(out["cls3"].float(), t["3class"], weight=CLS_W.to(out["cls3"].device))
        pfg = torch.softmax(out["cls3"].float(), 1)[:, 1:].sum(1, keepdim=True)
        inter = (pfg * t["mask"]).sum((1, 2, 3)); den = (pfg + t["mask"]).sum((1, 2, 3))
        L["dice"] = (1 - (2 * inter + 1) / (den + 1)).mean()
    if "mask" in out:
        m = out["mask"].float()
        L["bce"] = F.binary_cross_entropy_with_logits(m, t["mask"])
        L["dice"] = dice_loss(m, t["mask"])
    if "dist" in out:
        L["dist"] = 2.0 * ((torch.sigmoid(out["dist"].float()) - t["dist"]) ** 2 * fgw).mean()
    if "sdf" in out:
        L["sdf"] = 2.0 * ((torch.tanh(out["sdf"].float()) - t["sdf"]) ** 2 * fgw).mean()
    if "center" in out:
        w = 1.0 + 20.0 * t["center"]
        L["center"] = 4.0 * ((torch.sigmoid(out["center"].float()) - t["center"]) ** 2 * w).mean()
    if "hv" in out:
        d = (torch.tanh(out["hv"].float()) - t["hv"]) ** 2
        L["hv"] = 2.0 * (d * fgw).mean()
        p = torch.tanh(out["hv"].float())
        gx = p[:, 0, :, 1:] - p[:, 0, :, :-1]; tx = t["hv"][:, 0, :, 1:] - t["hv"][:, 0, :, :-1]
        gy = p[:, 1, 1:, :] - p[:, 1, :-1, :]; ty = t["hv"][:, 1, 1:, :] - t["hv"][:, 1, :-1, :]
        mk = t["mask"][:, 0]
        L["hv_grad"] = (((gx - tx) ** 2) * mk[:, :, 1:]).mean() + (((gy - ty) ** 2) * mk[:, 1:, :]).mean()
    if "density" in out:
        dens = F.softplus(out["density"].float() - 10.0)
        L["density"] = 1000.0 * ((dens - t["density"]) ** 2).mean()
        pc = dens.sum((1, 2, 3)); tc = t["count"].float()
        L["count"] = 0.1 * (torch.abs(pc - tc) / (tc + 1.0)).mean()
    return sum(L.values()), {k: float(v.detach()) for k, v in L.items()}


def heads_to_maps(out):
    r = {}
    if "cls3" in out:
        p = torch.softmax(out["cls3"].float(), 1)
        r["p_int"], r["p_bnd"] = p[:, 1], p[:, 2]
    if "mask" in out: r["p_mask"] = torch.sigmoid(out["mask"].float())[:, 0]
    if "dist" in out: r["dist"] = torch.sigmoid(out["dist"].float())[:, 0]
    if "sdf" in out: r["sdf"] = torch.tanh(out["sdf"].float())[:, 0]
    if "center" in out: r["center"] = torch.sigmoid(out["center"].float())[:, 0]
    if "hv" in out:
        hv = torch.tanh(out["hv"].float()); r["h"], r["v"] = hv[:, 0], hv[:, 1]
    if "density" in out: r["density"] = F.softplus(out["density"].float() - 10.0)[:, 0]
    return r
