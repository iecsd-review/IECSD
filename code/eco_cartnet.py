"""ECO-CartNet (Ecology-Chemistry-Optics Cartoon Network): the model of the paper
"ECO-CartNet: A Physics-Inspired Model for Sentiment Analysis of Indian Editorial Cartoons with Benchmarking of
Multimodal Large and Reasoning Language Models" (under review).

The three blocks:
  TMAM  Turing Morphogenetic Attention Module: Gierer-Meinhardt reaction-diffusion on the image-patch grid
  WICE  Wave Inversion Caption Encoder: Snell's law + Fresnel reflectance R between text and image, Householder reflection
  LVSD  Lotka-Volterra Sentiment Dynamics: the three classes compete as species; the prediction is the coexistence state

Inputs of ECOCartNet.forward (B = batch, N = g*g image patches, L = text tokens):
  P   (B, 1+N, d_img)  image tokens of a frozen encoder (paper: CLIP ViT-L/14, 16x16 grid); P[:, 0] is the pooled token
  T   (B, L, d_txt)    text tokens of a frozen encoder (paper: RoBERTa-base) of the text printed in the cartoon
  m   (B, L)           text mask (1 = token, 0 = padding)
  ht  (B,)             1 if the cartoon has printed text, else 0
  Vm  (B, N)           1 for image patches, 0 for letterbox padding
  G   (B, g_dim)       global embedding (paper: CLIP image + CLIP text embedding, 2 x 768)
  ds  (B,)             dataset id (0 = IECSD); a per-dataset bias absorbs label priors
Class order: 0 = Positive, 1 = Negative, 2 = Neutral.

Copyright (c) 2026 the authors. Provided for peer review only; see LICENSE.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("Positive", "Negative", "Neutral")
ORD = torch.tensor([2., 0., 1.])          # position on the polarity axis: Negative 0, Neutral 1, Positive 2 (CLASSES order)


def isp(y):
    """Inverse softplus."""
    return math.log(math.expm1(y))


def masked_softmax(logits, valid):
    return torch.softmax(logits.masked_fill(valid[:, None, :] < 0.5, -1e4), dim=-1)


def laplacian(x):
    k = x.new_tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=x.shape[1])


class TMAM(nn.Module):
    """Block 1. K activator-inhibitor (Gierer-Meinhardt) fields on the patch grid, run for T Euler steps:
        da/dt = Da lap(a) + rho a^2 / h - mu_a a + sigma,   dh/dt = Dh lap(h) + rho a^2 - mu_h h,
    with the source sigma computed from each patch. The final activator, sharpened by a learnt gamma, is the attention.
    A 1x1 read-out of log(a) predicts which patches carry lettering (self-supervised target).
    mode: 'gm' (proposed) | 'mean' (ablation: mean pooling)."""
    def __init__(self, d_in, d=256, K=4, T=60, dt=0.05, ratios=(5., 20., 60., 120.), mode="gm"):
        super().__init__()
        self.K, self.T, self.dt, self.mode = K, T, dt, mode
        self.norm = nn.LayerNorm(d_in)
        self.down = nn.Linear(d_in, d)
        self.src = nn.Linear(d_in, K)
        self.raw_Da = nn.Parameter(torch.full((K,), math.log(0.02 / 0.98)))
        self.raw_log_ratio = nn.Parameter(torch.log(torch.tensor(ratios[:K]) - 1.))
        self.raw_rho = nn.Parameter(torch.full((K,), isp(1.0)))
        self.raw_mua = nn.Parameter(torch.full((K,), isp(1.0)))
        self.raw_muh = nn.Parameter(torch.full((K,), isp(1.5)))
        self.raw_gamma = nn.Parameter(torch.full((K,), isp(4.0)))
        self.letter = nn.Conv2d(K, 1, 1)
        self.letter_lin = nn.Linear(d_in, 1)
        self.proj = nn.Sequential(nn.Linear(K * d + d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.2))

    def dynamics(self, sigma):
        p = lambda t: t.view(1, -1, 1, 1)
        Da = 0.5 * torch.sigmoid(self.raw_Da)
        Dh = torch.clamp(Da * (1 + torch.exp(self.raw_log_ratio)), max=0.2 / self.dt)      # inhibitor diffuses faster
        Da, Dh = p(Da), p(Dh)
        rho, mua, muh = p(F.softplus(self.raw_rho)), p(F.softplus(self.raw_mua)), p(F.softplus(self.raw_muh))
        a, h = 1.0 + sigma, torch.ones_like(sigma)
        for _ in range(self.T):
            da = Da * laplacian(a) + rho * a * a / (h + 1e-2) - mua * a + sigma
            dh = Dh * laplacian(h) + rho * a * a - muh * h
            a = torch.clamp(a + self.dt * da, 0.0, 20.0)
            h = torch.clamp(h + self.dt * dh, 1e-2, 50.0)
        return a

    def forward(self, patches, cls, valid):
        B, N, _ = patches.shape
        g = int(round(N ** 0.5))
        x = self.norm(patches)
        if self.mode == "gm":
            sigma = (F.softplus(self.src(x)) * valid[:, :, None]).transpose(1, 2).reshape(B, self.K, g, g)
            loga = torch.log(self.dynamics(sigma) + 1e-4)
            A = masked_softmax(F.softplus(self.raw_gamma).view(1, -1, 1) * loga.flatten(2), valid)
            letter = self.letter(loga).flatten(1)
        elif self.mode == "mean":
            A = (valid / valid.sum(1, keepdim=True).clamp_min(1.0))[:, None, :].expand(B, self.K, N)
            letter = self.letter_lin(x).squeeze(-1)
        else:
            raise ValueError(self.mode)
        v = torch.einsum("bkn,bnd->bkd", A, self.down(x)).flatten(1)
        return self.proj(torch.cat([v, cls], dim=1)), A, letter


class WICE(nn.Module):
    """Block 2. The text and the image are two media with refractive indices n_t and n_v (their ratio bounded to
    index_ratio). The angle of incidence comes from the disagreement of text and image, theta = (pi/4)(1 - cos).
    Snell's law and the unpolarised Fresnel reflectance give R in [0, 1]; the text vector is reflected by a Householder
    reflection weighted by R (only at R = 1 is its sentiment component reversed). R is a graded disagreement signal.
    A caption-match head (own vs swapped text) is the self-supervised target.
    mode: 'fresnel' (proposed) | 'fresnel_unbounded' (ablation) | 'none' (ablation: R = 0)."""
    def __init__(self, d_in=768, d=256, ds=64, mode="fresnel", index_ratio=(0.8, 1.25)):
        super().__init__()
        self.mode = mode
        self.r_max = 0.5 * math.log(index_ratio[1])
        self.txt = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d), nn.LayerNorm(d))
        self.w_t, self.w_v = nn.Linear(d, 1), nn.Linear(d, 1)
        self.s_t, self.s_v = nn.Linear(d, ds), nn.Linear(d, ds)
        self.u = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.match_scale, self.match_bias = nn.Parameter(torch.tensor(5.0)), nn.Parameter(torch.tensor(0.0))

    def encode(self, T, m, has_text):
        m = m.float().unsqueeze(-1)
        return self.txt((T * m).sum(1) / m.sum(1).clamp_min(1.0)) * has_text[:, None]

    def cos(self, c, v):
        return F.cosine_similarity(self.s_t(c), self.s_v(v), dim=-1)

    def match_logit(self, cos):
        return self.match_scale * cos + self.match_bias

    def forward(self, T, m, has_text, v):
        c = self.encode(T, m, has_text)
        cos = self.cos(c, v)
        theta = (math.pi / 2) * (1 - cos) / 2
        if self.mode == "fresnel_unbounded":
            n_t = 1 + F.softplus(self.w_t(c)).squeeze(-1)
            n_v = 1 + F.softplus(self.w_v(v)).squeeze(-1)
        else:
            n_t = torch.exp(self.r_max * torch.tanh(self.w_t(c))).squeeze(-1)
            n_v = torch.exp(self.r_max * torch.tanh(self.w_v(v))).squeeze(-1)
        sin_t = (n_t / n_v) * torch.sin(theta)
        cos_t = torch.sqrt(torch.clamp(1 - sin_t ** 2, min=1e-6))
        ci = torch.cos(theta)
        rs = (n_t * ci - n_v * cos_t) / (n_t * ci + n_v * cos_t + 1e-8)
        rp = (n_v * ci - n_t * cos_t) / (n_v * ci + n_t * cos_t + 1e-8)
        R = (0.5 * (rs ** 2 + rp ** 2)).clamp(0, 1) * has_text
        if self.mode in ("fresnel", "fresnel_unbounded"):
            u = F.normalize(self.u, dim=0)
            c2 = c - 2 * R[:, None] * (c @ u)[:, None] * u[None]
        elif self.mode == "none":
            R = R * 0
            c2 = c
        else:
            raise ValueError(self.mode)
        return c2, R, dict(cos=cos, theta=theta, critical=(sin_t >= 1).float() * has_text)


class LVSD(nn.Module):
    """Block 3. Competitive Lotka-Volterra dynamics of the three class 'species', dx_k/dt = r_k x_k (1 - sum_j a_kj x_j / K_k),
    with carrying capacities K from the evidence, an ordinal prior on the competition (classes further apart on the
    polarity axis compete more), and a coupling from the reflectance R. Logits are s * log x(T).
    mode: 'lv_ord' (proposed) | 'lv' (ablation: free competition matrix) | 'linear' (ablation: linear head)."""
    def __init__(self, dz, mode="lv_ord", T=40, dt=0.5, coupling=True):
        super().__init__()
        self.mode, self.T, self.dt, self.coupling = mode, T, dt, coupling
        self.ev = nn.Sequential(nn.Dropout(0.3), nn.Linear(dz, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 3))
        self.raw_alpha = nn.Parameter(torch.full((3, 3), math.log(0.4 / 0.6)) if mode == "lv" else torch.zeros(3, 3))
        self.raw_a0, self.raw_a1 = nn.Parameter(torch.tensor(isp(0.3))), nn.Parameter(torch.tensor(isp(0.4)))
        self.raw_lam = nn.Parameter(torch.tensor(isp(1.0)))
        self.raw_r = nn.Parameter(torch.zeros(3))
        self.log_scale = nn.Parameter(torch.zeros(()))

    def alpha(self, R):
        eye = torch.eye(3, device=R.device)
        if self.mode == "lv_ord":
            o = ORD.to(R.device)
            dist = (o[:, None] - o[None, :]).abs() / 2
            off = (F.softplus(self.raw_a0) + F.softplus(self.raw_a1) * dist + 0.3 * torch.tanh(self.raw_alpha)).clamp_min(0)
        else:
            off = 2 * torch.sigmoid(self.raw_alpha)
        A = (off * (1 - eye) + eye).unsqueeze(0).expand(R.shape[0], 3, 3)
        if self.coupling:                                   # text-image disagreement strengthens Negative against Positive
            E = torch.zeros(3, 3, device=R.device)
            E[0, 1] = 1.0
            A = A + (F.softplus(self.raw_lam) * R)[:, None, None] * E
        return A

    def forward(self, z, R):
        if self.mode == "linear":
            return self.ev(z), {}
        K = F.softplus(self.ev(z)) + 0.05
        A = self.alpha(R)
        r = (0.1 + 1.9 * torch.sigmoid(self.raw_r)).unsqueeze(0)
        logx = z.new_full((z.shape[0], 3), -math.log(3.0))
        for _ in range(self.T):
            x = logx.exp()
            logx = torch.clamp(logx + self.dt * r * (1 - torch.einsum("bkj,bj->bk", A, x) / K), -30.0, 10.0)
        return logx * self.log_scale.exp(), dict(x=logx.exp())


class ECOCartNet(nn.Module):
    """ECO-CartNet: TMAM -> WICE -> LVSD, plus a global branch (dropped for 30% of the training batches).
    Returns the logits and the read-outs of the blocks (attention A, reflectance R, lettering map, populations x)."""
    def __init__(self, d_img=1024, d_txt=768, g_dim=1536, d=256, K=4, tmam_steps=60, tmam="gm", wice="fresnel",
                 lvsd="lv_ord", use_global=True, global_dropout=0.3, wice_index_ratio=(0.8, 1.25), n_ds=2):
        super().__init__()
        self.use_global, self.g_drop = use_global, global_dropout
        self.drop_in = nn.Dropout(0.1)
        self.tmam = TMAM(d_img, d=d, K=K, T=tmam_steps, mode=tmam)
        self.wice = WICE(d_in=d_txt, d=d, mode=wice, index_ratio=wice_index_ratio)
        self.gproj = nn.Sequential(nn.LayerNorm(g_dim), nn.Dropout(0.2), nn.Linear(g_dim, d), nn.GELU())
        self.lvsd = LVSD(3 * d + 2, mode=lvsd)
        self.ds_bias = nn.Embedding(n_ds, 3)
        nn.init.zeros_(self.ds_bias.weight)

    def forward(self, P, T, m, ht, Vm, G, ds):
        P, T = self.drop_in(P), self.drop_in(T)
        cls, patches = P[:, 0], P[:, 1:]
        v, A, letter = self.tmam(patches, cls, Vm)
        c2, R, wx = self.wice(T, m, ht, v)
        g = self.gproj(G)
        if not self.use_global:
            g = g * 0
        elif self.training and self.g_drop > 0:
            g = g * (torch.rand(len(g), 1, device=g.device) > self.g_drop).float()
        logits, lx = self.lvsd(torch.cat([v, c2, g, R[:, None], ht[:, None]], 1), R)
        ar = torch.arange(len(T), device=T.device)
        perm = torch.roll(ar, 1)                            # the next cartoon's text is the 'swapped' caption
        cos_neg = self.wice.cos(self.wice.encode(T[perm], m[perm], ht[perm]), v)
        return logits + self.ds_bias(ds), dict(A=A, R=R, letter=letter, cos=wx["cos"], cos_neg=cos_neg,
                                               neg_ok=ht * ht[perm] * (perm != ar).float(), critical=wx["critical"], **lx)

    def ssl_loss(self, ex, LM, Vm, ht, lam_letter=0.5, lam_match=0.5):
        """Self-supervised block tasks: lettering map (LM: per-patch OCR targets, -1 = unknown) and caption match."""
        loss = ex["R"].new_zeros(())
        ok = LM[:, 0] >= 0
        if lam_letter > 0 and ok.any():
            w = Vm[ok]
            bce = F.binary_cross_entropy_with_logits(ex["letter"][ok], LM[ok].float(), pos_weight=ex["R"].new_tensor(2.0), reduction="none")
            loss = loss + lam_letter * (bce * w).sum() / w.sum().clamp_min(1)
        if lam_match > 0 and ht.sum() > 1:
            pos = F.binary_cross_entropy_with_logits(self.wice.match_logit(ex["cos"]), torch.ones_like(ht), reduction="none")
            neg = F.binary_cross_entropy_with_logits(self.wice.match_logit(ex["cos_neg"]), torch.zeros_like(ht), reduction="none")
            loss = loss + lam_match * 0.5 * ((pos * ht).sum() / ht.sum() + (neg * ex["neg_ok"]).sum() / ex["neg_ok"].sum().clamp_min(1))
        return loss


if __name__ == "__main__":                                  # shape check with random inputs
    torch.manual_seed(0)
    B, g, L = 4, 16, 96
    net = ECOCartNet()
    P, T = torch.randn(B, 1 + g * g, 1024), torch.randn(B, L, 768)
    m, ht, Vm = torch.ones(B, L), torch.tensor([1., 1., 0., 1.]), torch.ones(B, g * g)
    G, ds = torch.randn(B, 1536), torch.zeros(B, dtype=torch.long)
    logits, ex = net(P, T, m, ht, Vm, G, ds)
    print("logits", tuple(logits.shape), "| attention", tuple(ex["A"].shape), "| reflectance R", ex["R"].detach().numpy().round(4),
          "| trainable parameters", sum(p.numel() for p in net.parameters() if p.requires_grad))
