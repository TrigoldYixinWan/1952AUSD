"""Train and validate the quadruped v3 reward ensemble from audited human preferences."""
import argparse
import json
import math
import tempfile
import time
STARTED = time.perf_counter()

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm as sn

from prepare_quadruped_dataset_v3 import (CACHE, DATA, DOGS, EXPORT, INDEX, MASKS, REGIMES,
                                          ROOT, read_jsonl, require, sha256)

OOD_FILE = CACHE / "quadruped_ood_corruptions_v3.pt"
KINDS = ("jitter", "skating", "tilt_collapse")
GRID = (16, 16, 16, 1024)


def pair_regime(row):
    return REGIMES.index(row["regime_k"])


def normalized_fg_pool(z, m):
    weighted_sum = (z * m.unsqueeze(-1)).sum((1, 2, 3), dtype=torch.float32)
    mass = m.sum((1, 2, 3), dtype=torch.float32).clamp_min(1e-6)
    return F.normalize(weighted_sum / mass[:, None], dim=-1)


class ClipStore:
    """Contiguous fp16 clip bank, backed by CUDA or pinned host memory for training."""
    def __init__(self, device, smoke):
        rows = read_jsonl(INDEX)
        self.device = device
        self.smoke = smoke
        self.meta = {r["clip_id"]: r for r in rows}
        self.originals = list(self.meta)
        require(len(self.meta) == len(rows) == 360, "Invalid quadruped index")
        self.z, self.m, self.corrupt = {}, {}, {}
        with np.load(MASKS, allow_pickle=False) as data:
            arrays = dict(zip(data["clip_ids"].tolist(), data["masks"]))
        by_shard = defaultdict(list)
        for r in rows:
            by_shard[r["shard_path"]].append(r)
        for filename, group in by_shard.items():
            shard = torch.load(filename, map_location="cpu", mmap=True, weights_only=True)
            tokens = shard["tokens"]
            require(tokens.dtype == torch.float16 and tokens.shape == (len(shard["clip_ids"]), *GRID),
                    f"Invalid shard: {filename}")
            for r in group:
                cid, i = r["clip_id"], r["shard_idx"]
                require(shard["clip_ids"][i] == cid, f"Shard/index mismatch: {cid}")
                z, m = tokens[i], torch.from_numpy(arrays[cid])
                if smoke:
                    # Two times and two patches in each camera panel, from actual cache entries.
                    z, m = z[4::8, 4::8, 6::4][:, :, :2].contiguous(), m[4::8, 4::8, 6::4][:, :, :2].contiguous()
                self.z[cid], self.m[cid] = z, m
        self.regime = {c:REGIMES.index(r["regime"]) for c,r in self.meta.items()}

    def finalize_bank(self):
        self.slot = {cid: slot for slot, cid in enumerate(self.z)}
        example = self.originals[0]
        self.z_bank = self.z[example].new_empty((len(self.slot), *self.z[example].shape))
        self.m_bank = self.m[example].new_empty((len(self.slot), *self.m[example].shape))
        # Only the perturbed training view still needs the raw mmap-backed tokens.
        self.raw_train_z = {}
        for cid, slot in self.slot.items():
            raw = self.z.pop(cid)
            if cid not in self.corrupt and self.meta[cid]["split"] == "train":
                self.raw_train_z[slot] = raw
            self.z_bank[slot].copy_(raw)
            self.m_bank[slot].copy_(self.m.pop(cid))
        del self.z, self.m
        self.zbar_bank = torch.empty((len(self.slot), self.z_bank.shape[-1]), dtype=torch.float32)
        self.bank_bytes = sum(bank.numel() * bank.element_size()
                              for bank in (self.z_bank, self.m_bank, self.zbar_bank))
        if not self.smoke and self.device.type == "cuda":
            free_bytes = torch.cuda.mem_get_info(self.device)[0]
            if free_bytes > self.bank_bytes + 4 * 1024**3:
                self.z_bank = self.z_bank.to(self.device)
                self.m_bank = self.m_bank.to(self.device)
                self.zbar_bank = self.zbar_bank.to(self.device)
            else:
                self.z_bank = self.z_bank.pin_memory()
                self.m_bank = self.m_bank.pin_memory()
                self.zbar_bank = self.zbar_bank.pin_memory()

        for start in range(0, len(self.slot), 32):
            chunk = slice(start, start + 32)
            raw = self.z_bank[chunk]
            self.zbar_bank[chunk].copy_(normalized_fg_pool(raw, self.m_bank[chunk]))
            raw.copy_(F.layer_norm(raw.float(), (1024,)).half())
        self.pre_normed = True

    def contextualize(self, rows):
        for r in rows:
            for side in ("clip_a", "clip_b"):
                cid = r[side]
                if self.regime[cid] != pair_regime(r):
                    alias = cid + "@" + r["regime_k"]
                    self.meta[alias], self.regime[alias] = self.meta[cid], pair_regime(r)
                    self.slot[alias] = self.slot[cid]
                    r[side] = alias

    def _batch_indices(self, ids):
        index = torch.tensor([self.slot[cid] for cid in ids], dtype=torch.long, device=self.z_bank.device)
        regime = torch.tensor([self.regime[cid] for cid in ids], dtype=torch.long, device=self.device)
        return index, regime

    def prior_inputs(self, ids):
        index, regime = self._batch_indices(ids)
        return regime, self.zbar_bank.index_select(0, index).to(self.device)

    def get(self, ids):
        index, regime = self._batch_indices(ids)
        if self.z_bank.device == self.device:
            return (self.z_bank.index_select(0, index), self.m_bank.index_select(0, index),
                    regime, self.zbar_bank.index_select(0, index))

        # CPU gathers need pinned output buffers even when their source bank is pinned.
        tokens = torch.empty((len(ids), *self.z_bank.shape[1:]), dtype=self.z_bank.dtype, pin_memory=True)
        masks = torch.empty((len(ids), *self.m_bank.shape[1:]), dtype=self.m_bank.dtype, pin_memory=True)
        zbar = torch.empty((len(ids), self.zbar_bank.shape[-1]), dtype=torch.float32, pin_memory=True)
        torch.index_select(self.z_bank, 0, index, out=tokens)
        torch.index_select(self.m_bank, 0, index, out=masks)
        torch.index_select(self.zbar_bank, 0, index, out=zbar)
        return (tokens.to(self.device, non_blocking=True), masks.to(self.device, non_blocking=True),
                regime, zbar.to(self.device, non_blocking=True))

    def perturbed_zbar(self, ids, masks):
        raw = torch.empty((len(ids), *self.z_bank.shape[1:]), dtype=self.z_bank.dtype, pin_memory=masks.is_cuda)
        for i, cid in enumerate(ids):
            raw[i].copy_(self.raw_train_z[self.slot[cid]])
        return normalized_fg_pool(raw.to(self.device, non_blocking=masks.is_cuda), masks)

    def add_corruption(self, source, kind, tokens, masks):
        cid = source + "#" + kind
        self.corrupt[cid] = dict(self.meta[source], source_clip_id=source, corruption=kind)
        self.z[cid], self.m[cid], self.meta[cid] = tokens, masks, self.corrupt[cid]
        self.regime[cid] = self.regime[source]


def ood_sources(store):
    # Quality metadata is restricted to the explicitly clean video-source pool.
    clean = [c for c in store.originals if store.meta[c]["quality_tier"] == "clean"]
    train = []
    for dog in DOGS:
        for k in range(2):
            pool = [c for c in clean if store.meta[c]["embodiment"] == dog and store.regime[c] == k
                    and store.meta[c]["split"] == "train"]
            train.extend(sorted(pool)[:3])
    test = [c for c in clean if store.meta[c]["split"] == "test"]
    takes = lambda ids: {store.meta[c]["source_take"] for c in ids}
    require(train and test and takes(train).isdisjoint(takes(test)), "Corruption split leakage")
    return train, test


def foreground(video, pooled):
    """Refine pooled renderer segmentation on decoded pixels, independently in both camera panels."""
    import cv2
    result = []
    for i, frame in enumerate(video):
        soft = cv2.resize(pooled[i//2].astype(np.float32), (256, 256))
        init = np.where(soft < .005, cv2.GC_BGD, np.where(soft > .85, cv2.GC_FGD,
                        np.where(soft >= .20, cv2.GC_PR_FGD, cv2.GC_PR_BGD))).astype(np.uint8)
        for region in (slice(0, 128), slice(128, 256)):
            part = init[region]
            if (part == cv2.GC_BGD).any() and (part == cv2.GC_PR_FGD).any():
                cv2.grabCut(frame[region], part, None, np.zeros((1, 65), np.float64),
                            np.zeros((1, 65), np.float64), 2, cv2.GC_INIT_WITH_MASK)
        result.append((init % 2).astype(np.float32))
    return np.stack(result)


def video_corruptions(video, masks, seed):
    import cv2
    rng = np.random.default_rng(seed)
    blocks = np.arange(32).reshape(4, 4, 2)
    idx = np.concatenate([group[rng.permutation(4)].ravel() for group in blocks])
    idx[3::5] = idx[2::5][:len(idx[3::5])]
    yield "jitter", video[idx], masks[idx]
    sign = rng.choice([-1., 1.])
    for kind in KINDS[1:]:
        frames, warped_masks = [], []
        for t in range(32):
            src = 0 if kind == "skating" else t
            frame, mask = video[src], masks[src]
            image, tracked = np.empty_like(frame), np.empty_like(mask)
            amount = t / 31
            for y in (0, 128):
                tile, alpha = frame[y:y+128], mask[y:y+128]
                ground = cv2.inpaint(tile, cv2.dilate(alpha.astype(np.uint8), np.ones((5, 5), np.uint8)),
                                      5, cv2.INPAINT_TELEA)
                yy, xx = np.nonzero(alpha)
                center = (float(xx.mean()), float(yy.mean())) if len(xx) else (128., 64.)
                transform = cv2.getRotationMatrix2D(center, sign*42*amount if kind == "tilt_collapse" else 0., 1.)
                if kind == "skating":
                    transform[0, 2] += sign * 55 * amount
                else:
                    transform[1, 2] += 28 * amount
                dest_mask = cv2.warpAffine(alpha, transform, (256, 128))
                premult = cv2.warpAffine(tile.astype(np.float32)*alpha[..., None], transform, (256, 128))
                image[y:y+128] = np.clip(premult + ground*(1-dest_mask[..., None]), 0, 255).astype(np.uint8)
                tracked[y:y+128] = dest_mask
            frames.append(image)
            warped_masks.append(tracked)
        yield kind, np.stack(frames), np.stack(warped_masks)


@torch.inference_mode()
def extract_ood(store, sources):
    import cv2
    from extract_vjepa_and_queues_v3 import decode
    from transformers import AutoVideoProcessor, VJEPA2Model
    checkpoint = ROOT/"models/vjepa2-vitl-fpc64-256"
    encoder = proc = None
    try:
        proc = AutoVideoProcessor.from_pretrained(checkpoint, local_files_only=True)
        encoder = VJEPA2Model.from_pretrained(checkpoint, local_files_only=True, dtype=torch.float16,
                 attn_implementation="sdpa").eval().requires_grad_(False).to("cuda:0")
        records = {}
        for source in sources:
            row = store.meta[source]
            cv2.setRNGSeed(int(row["seed"]) % (2**31-1))
            video = decode(row)
            masks = foreground(video, store.m[source].numpy())
            for kind, frames, tracked in video_corruptions(video, masks, row["seed"]):
                pixels = proc([frames], do_resize=False, do_center_crop=False, do_sample_frames=False,
                              return_tensors="pt").pixel_values_videos.to("cuda:0", torch.float16)
                require(pixels.shape == (1, 32, 3, 256, 256), "Encoder input lattice changed")
                hidden = encoder.get_vision_features(pixels)
                require(hidden.shape == (1, 4096, 1024) and hidden.isfinite().all(), "Invalid OOD tokens")
                pooled = tracked.reshape(16, 2, 16, 16, 16, 16).mean(axis=(1, 3, 5))
                records[source+"#"+kind] = (hidden.reshape(GRID).half().cpu(), torch.from_numpy(pooled).half())
                del pixels, hidden
        return records
    finally:
        del encoder, proc
        torch.cuda.empty_cache()


def load_ood(store, smoke):
    train, test = ood_sources(store)
    if smoke:
        # One training negative and three test negatives exercise split and AUROC logic.
        for source, kind in zip([train[0], *test[:3]], [KINDS[0], *KINDS]):
            z, m = store.z[source], store.m[source]
            if kind == "jitter":
                z, m = z.flip((0,)), m.flip((0,))
            elif kind == "skating":
                z, m = z[:1].expand_as(z).roll(1, 2), m[:1].expand_as(m).roll(1, 2)
            else:
                z, m = z.flip((1, 2)), m.flip((1, 2))
            store.add_corruption(source, kind, z, m)
        return "synthetic"
    sources = train + test
    expected = {s+"#"+kind for s in sources for kind in KINDS}
    signature = dict(version=1, sources=sources, index_sha256=sha256(INDEX), masks_sha256=sha256(MASKS))
    cache = torch.load(OOD_FILE, weights_only=True, mmap=True, map_location="cpu") if OOD_FILE.exists() else {}
    cache_status = "hit"
    if cache.get("signature") != signature or set(cache.get("records", {})) != expected:
        cache_status = "built"
        cache = dict(signature=signature, records=extract_ood(store, sources))
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            temp = Path(folder)/OOD_FILE.name
            torch.save(cache, temp)
            temp.replace(OOD_FILE)
    for name, (z, m) in cache["records"].items():
        require(z.shape == GRID and m.shape == GRID[:3] and z.dtype == m.dtype == torch.float16,
                f"Corrupt OOD cache entry {name}")
        store.add_corruption(*name.rsplit("#", 1), z, m)
    return cache_status


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, alpha):
        ctx.alpha = alpha
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class QuadrupedM4v2Member(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.norm = nn.LayerNorm(1024, elementwise_affine=False)
        self.project = sn(nn.Linear(1024, 128))
        self.drop = nn.Dropout(0.25)
        self.queries = nn.Parameter(torch.randn(4, 128) * 0.02)
        self.q = sn(nn.Linear(128, 128))
        self.k = sn(nn.Linear(128, 128))
        self.v = sn(nn.Linear(128, 128))
        self.log_gamma = nn.Parameter(torch.zeros(4))
        self.combine = sn(nn.Linear(512, 128))
        self.t_pos = nn.Parameter(torch.randn(1, 16, 128) * 0.02)
        self.temporal = nn.Sequential(sn(nn.Conv1d(256, 128, 3, padding=1)), nn.GELU(),
                                      sn(nn.Conv1d(128, 128, 3, padding=1)))
        self.time_key = sn(nn.Linear(128, 128))
        self.time_query = nn.Embedding(2, 128)
        self.time_score = sn(nn.Linear(128, 1))
        self.bottleneck = sn(nn.Linear(128, 32))
        self.film = nn.Embedding(2, 64)
        nn.init.zeros_(self.film.weight)
        self.reward = nn.Sequential(sn(nn.Linear(32, 64)), nn.GELU(), sn(nn.Linear(64, 1)))
        self.identity = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 3))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.prior = nn.Sequential(nn.Linear(1026, 128), nn.GELU(), nn.Linear(128, 1))
        self.prior.requires_grad_(False)
        assert all(not p.requires_grad for p in self.prior.parameters())
        self.register_buffer("prior_mean", torch.tensor(0.))
        self.register_buffer("prior_scale", torch.tensor(1.))

    @torch.no_grad()
    def raw_prior(self, z, m, regime, zbar=None):
        if zbar is None:
            zbar = normalized_fg_pool(z, m)
        context = F.one_hot(regime, 2).to(zbar.dtype)
        return self.prior(torch.cat((zbar, context), -1)).flatten()

    def forward(self, z, m, regime, alpha_grl=None, zbar=None, pre_normed=False):
        b, t, height, width, _ = z.shape
        s = height * width
        x = z.flatten(2, 3)
        if not pre_normed:
            x = self.norm(x.float())
        elif zbar is None:
            raise ValueError("Pre-normalized tokens require zbar pooled from raw tokens")
        if x.is_cuda and pre_normed:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                proj = self.project(x)
            tokens = self.drop(proj.float())
        else:
            tokens = self.drop(self.project(x.float()))
        query = self.q(self.queries).view(4, 4, 32).transpose(0, 1)
        key = self.k(tokens).view(b, t, s, 4, 32).transpose(2, 3)
        value = self.v(tokens).view(b, t, s, 4, 32).transpose(2, 3)
        logits = query @ key.transpose(-1, -2) / math.sqrt(32)
        bias = m.reshape(b, t, 1, 1, s).float().clamp(1e-3, 1).log()
        logits = logits + self.log_gamma.exp().view(1, 1, 4, 1, 1) * bias
        pooled = (logits.softmax(-1).to(value.dtype) @ value).transpose(2, 3)
        u = self.combine(pooled.reshape(b, t, 512)) + self.t_pos[:, :t]
        du = torch.diff(u, dim=1, prepend=u[:, :1])
        u = u + self.temporal(torch.cat((u, du), -1).transpose(1, 2)).transpose(1, 2)
        weights = self.time_score((self.time_key(u) + self.time_query(regime)[:, None]).tanh())
        h = F.normalize(self.bottleneck((weights.softmax(1) * u).sum(1)), dim=-1)
        gamma, beta = self.film(regime).chunk(2, -1)
        learned = self.reward(h * (1 + gamma) + beta).flatten()
        prior = (self.raw_prior(z, m, regime, zbar=zbar) - self.prior_mean) / self.prior_scale
        ident = None if alpha_grl is None else self.identity(GradReverse.apply(h, alpha_grl))
        return learned + 0.5 * prior, h, ident


def human_rates(rows):
    wins, games = Counter(), Counter()
    for r in rows:
        a, b = r["clip_a"], r["clip_b"]
        label = r["label"]
        votes = (0., 0.) if label == "both_bad" else (float(label), 1-float(label))
        for cid, win in zip((a, b), votes):
            wins[cid] += win
            games[cid] += 1
    return {cid: wins[cid]/games[cid] for cid in games}


def take_bootstrap(rows, meta, rng):
    takes = sorted({meta[r[key]]["source_take"] for r in rows for key in ("clip_a", "clip_b")})
    count = min(len(takes)-1, round(.85 * len(takes)))
    # Choose the group holdout first. Resample complete in-bag groups with positive
    # multiplicities so that 85% of unique takes actually remain represented.
    for _ in range(1000):
        bag = sorted(rng.choice(takes, count, replace=False).tolist())
        weight = dict(zip(bag, 1 + rng.multinomial(count, np.full(count, 1/count))))
        train, weights, oob = [], [], []
        for r in rows:
            a, b = (meta[r[key]]["source_take"] for key in ("clip_a", "clip_b"))
            if a in weight and b in weight:
                train.append(r)
                weights.append(weight[a] * (weight[b] if b != a else 1))
            elif a not in weight and b not in weight:
                oob.append(r)
        if train and oob and any(r["label"] != "both_bad" for r in oob):
            return train, np.array(weights)/sum(weights), oob, bag, sorted(set(takes)-set(bag))
    raise ValueError("Cannot construct a take-disjoint OOB validation fold")


def scores(model, store, ids, batch_size):
    ids = list(dict.fromkeys(ids))
    values, embeddings = {}, {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start+batch_size]
            z, m, k, zbar = store.get(batch)
            u, h, _ = model(z, m, k, zbar=zbar, pre_normed=store.pre_normed)
            values.update(zip(batch, u.float().cpu().tolist()))
            embeddings.update(zip(batch, h.float().cpu().numpy()))
    return values, embeddings


def pair_objective(a, b, labels):
    bad = torch.tensor([v == "both_bad" for v in labels], device=a.device)
    target = a.new_tensor([.5 if v == "both_bad" else .05 + .9*float(v) for v in labels])
    bt = F.binary_cross_entropy_with_logits(a-b, target, reduction="none")
    bad_loss = .5 * (F.softplus(a+.5) + F.softplus(b+.5))
    return ((bt * ~bad).sum() / (~bad).sum().clamp_min(1) +
            .5 * (bad_loss * bad).sum() / bad.sum().clamp_min(1))


def perturb(m, rng):
    if rng.random() < .5:
        axis, step = int(rng.choice([-1, -2])), int(rng.choice([-1, 1]))
        rolled = m.roll(step, axis)
        rolled.select(axis, 0 if step == 1 else m.size(axis)-1).zero_()
        return rolled
    return m * (torch.rand_like(m) >= .15)


def member_step(model, store, rows, buckets, corrupt, rng, alpha):
    a, b = ([r[key] for r in rows] for key in ("clip_a", "clip_b"))
    ids = list(dict.fromkeys(a+b))
    # Explicitly sample one cross-robot, same-regime and same human-preference bucket.
    eligible = [groups for groups in buckets.values() if len(groups) >= 2]
    aligned = []
    if eligible:
        groups = eligible[rng.integers(len(eligible))]
        aligned = [str(rng.choice(groups[dog])) for dog in rng.choice(sorted(groups), 2, replace=False)]
    challenge = []
    if corrupt:
        cid, anchors = corrupt[rng.integers(len(corrupt))]
        challenge = [cid, str(rng.choice(anchors))]
    ids = list(dict.fromkeys(ids+aligned+challenge))
    pos = {cid: i for i,cid in enumerate(ids)}
    z, m, k, zbar = store.get(ids)
    u, h, logits = model(z, m, k, alpha, zbar=zbar, pre_normed=store.pre_normed)
    ia, ib = ([pos[cid] for cid in side] for side in (a, b))
    loss = pair_objective(u[ia], u[ib], [r["label"] for r in rows])
    real = list(dict.fromkeys(ia+ib))
    robots = torch.tensor([DOGS.index(store.meta[ids[i]]["embodiment"]) for i in real], device=z.device)
    loss = loss + .15 * F.cross_entropy(logits[real], robots)
    if aligned:
        i, j = (pos[c] for c in aligned)
        loss = loss + .15 * (1 - torch.dot(h[i], h[j]))
    # Disable stochastic dropout and spectral-norm power iteration on both views.
    model.eval()
    ix = real[:min(2, len(real))]
    zu, mu, ku = z[ix], m[ix], k[ix]
    ui, hi, _ = model(zu, mu, ku, zbar=zbar[ix], pre_normed=store.pre_normed)
    perturbed = perturb(mu, rng)
    pooled = store.perturbed_zbar([ids[i] for i in ix], perturbed)
    up, hp, _ = model(zu, perturbed, ku, zbar=pooled, pre_normed=store.pre_normed)
    model.train()
    loss = loss + .25 * ((hi-hp).square().sum(-1).mean() + (ui-up).square().mean())
    if challenge:
        uc, ua = (u[pos[c]] for c in challenge)
        loss = loss + .35 * (F.relu(1.5 + uc - ua) + F.softplus(uc + .5))
    return loss


def fit_member(store, rows, seed, epochs, batch, infer_batch, smoke, patience, lr):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train, weights, oob, bag, held = take_bootstrap(rows, store.meta, rng)
    model = QuadrupedM4v2Member(seed + 9000).to(store.device)
    rates = human_rates(train)
    buckets = defaultdict(lambda: defaultdict(list))
    for cid, rate in rates.items():
        if rate >= .70 or rate <= .30:
            buckets[(store.regime[cid], rate >= .70)][store.meta[cid]["embodiment"]].append(cid)
    corrupt = []
    allowed = {store.meta[c]["embodiment"] for c in rates}
    for cid, info in store.corrupt.items():
        if info["split"] == "train" and info["source_take"] in bag and info["embodiment"] in allowed:
            anchors = [a for group in buckets[(store.regime[cid], True)].values() for a in group]
            if anchors:
                corrupt.append((cid, anchors))
    with torch.no_grad():
        raw = []
        keys = sorted(rates)
        for i in range(0, len(keys), infer_batch):
            regime, zbar = store.prior_inputs(keys[i:i+infer_batch])
            raw.append(model.raw_prior(None, None, regime, zbar=zbar))
        raw = torch.cat(raw)
        model.prior_mean.copy_(raw.mean())
        model.prior_scale.copy_(raw.std(unbiased=False).clamp_min(1e-5))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
    best, stale, history, state = float("inf"), 0, [], None
    for epoch in range(epochs):
        model.train()
        draw = rng.choice(len(train), size=batch if smoke else len(train), replace=True, p=weights)
        losses = []
        for i in range(0, len(draw), batch):
            pairs = [train[j] for j in draw[i:i+batch]]
            loss = member_step(model, store, pairs, buckets, corrupt, rng,
                               .5 * epoch / max(1, epochs-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        oob_u, _ = scores(model, store, [r[key] for r in oob for key in ("clip_a", "clip_b")], infer_batch)
        ua, ub = (torch.tensor([oob_u[r[key]] for r in oob]) for key in ("clip_a", "clip_b"))
        valid = pair_objective(ua, ub, [r["label"] for r in oob]).item()
        history.append(dict(epoch=epoch+1, loss=float(np.mean(losses)), oob_loss=valid))
        if valid < best:
            best, stale = valid, 0
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    return model.eval().requires_grad_(False), dict(seed=seed, inbag_takes=bag, oob_takes=held,
             inbag_pairs=len(train), oob_pairs=len(oob), train_corruptions=len(corrupt),
             best_oob_loss=best, epochs=history)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def pair_nll(logits, targets):
    return float(np.mean(np.logaddexp(0., logits) - targets * logits))


def fit_temperature(logits, y):
    # Convex BT likelihood in inverse temperature, bounded to keep separable fits finite.
    lo, hi = 0.05, 20.
    for _ in range(50):
        mid = (lo + hi) / 2
        if np.mean(logits * (sigmoid(logits * mid) - y)) > 0:
            hi = mid
        else:
            lo = mid
    return 1 / ((lo + hi) / 2)


def reliability(p, y):
    bins = []
    for i in range(10):
        use = np.minimum((p * 10).astype(int), 9) == i
        if use.any():
            bins.append(dict(count=int(use.sum()), predicted=float(p[use].mean()),
                             observed=float(y[use].mean())))
    return dict(bins=bins, ece=sum(b["count"] * abs(b["observed"] - b["predicted"])
                                   for b in bins) / len(y) if len(y) else None)


def accuracy(hits, selection):
    return dict(correct=int(hits[selection].sum()), count=int(selection.sum()),
                accuracy=float(hits[selection].mean()) if selection.any() else None)


def evaluate_pairs(rows, score, temperatures):
    # A both_bad vote supplies absolute evidence, with no ordering to predict.
    ordered = [r for r in rows if str(r["label"]) != "both_bad"]
    if not ordered:
        raise ValueError("No ordered evaluation pairs")
    ds = np.stack([score[r["clip_a"]] - score[r["clip_b"]] for r in ordered])
    logits = ds.mean(axis=1)
    y = np.array([float(r["label"]) for r in ordered])
    ks = np.array([pair_regime(r) for r in ordered])
    post = logits / np.array([temperatures[k] for k in ks])
    p = sigmoid(post)
    binary = y != .5
    ties = ~binary
    hits = (p >= .5) == y
    three = np.where(abs(p - .5) < .12, .5, (p >= .5).astype(float))
    def calibrated(logit):
        return dict(nll=pair_nll(logit, y), **reliability(sigmoid(logit), y),
                    binary_nll=pair_nll(logit[binary], y[binary]) if binary.any() else None,
                    binary_reliability=reliability(sigmoid(logit[binary]), y[binary]))
    result = dict(pairs=len(rows), both_bad_excluded=len(rows)-len(y),
                  overall_three_class=accuracy(three == y, np.ones(len(y), bool)),
                  binary=accuracy(hits, binary), unanimous_binary=accuracy(hits, binary & np.array(
                      [r["consensus_strength"] == "unanimous_3of3" for r in ordered])),
                  cross_embodiment=accuracy(hits, binary & np.array([r["is_cross_embodiment"] for r in ordered])),
                  per_regime={name: accuracy(hits, binary & (ks == k)) for k,name in enumerate(REGIMES)},
                  per_robot={robot: accuracy(hits, binary & np.array([
                      r["embodiment_a"] == r["embodiment_b"] == robot for r in ordered])) for robot in DOGS},
                  tie_count=int(ties.sum()), tie_probability_mae=float(abs(p[ties]-.5).mean()) if ties.any() else None,
                  tie_mean_probability=float(p[ties].mean()) if ties.any() else None,
                  before=calibrated(logits), after=calibrated(post))
    return result


def auroc(clean, corrupt):
    # Mann-Whitney form, including half credit for equal detection scores.
    diffs = np.subtract.outer(corrupt, clean)
    if diffs.size:
        return float(((diffs > 0) + .5 * (diffs == 0)).mean())
    return None


def ensemble_scores(members, store, ids, batch):
    ids = list(dict.fromkeys(ids))
    by_member = [scores(member, store, ids, batch) for member in members]
    utilities = {c:np.array([u[c] for u, _ in by_member]) for c in ids}
    mean_h = {}
    for c in ids:
        h = np.stack([h[c] for _, h in by_member]).mean(0)
        mean_h[c] = h / max(1e-12, np.linalg.norm(h))
    return utilities, mean_h


def identity_probe(store, h):
    # Supervised diagnostic only. No probe output feeds reward fitting or calibration.
    def matrix(split):
        ids = [c for c in store.originals if store.meta[c]["split"] == split]
        return np.stack([h[c] for c in ids]), np.array([DOGS.index(store.meta[c]["embodiment"]) for c in ids])
    x, y = matrix("train")
    test, actual = matrix("test")
    center, scale = x.mean(0), x.std(0).clip(1e-5)
    x, test = (x-center)/scale, (test-center)/scale
    targets = np.eye(3)[y]
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (targets-targets.mean(0)))
    pred = (test @ w + targets.mean(0)).argmax(1)
    return dict(chance=1/3, train_count=len(y), test_count=len(actual),
                accuracy=float((pred == actual).mean()), feature="normalized mean member h",
                method="three-class ridge, alpha=1, train-only standardization")


def support_distance(h, bank):
    # Fifth-nearest cosine distance on the unit sphere.
    k = min(5, len(bank))-1
    distances = np.clip(1 - bank @ h, 0., 2.)
    return float(np.partition(distances, k)[k])


def reference_lcb(utility, references):
    diffs = utility[None, :] - references
    return diffs.mean(1) - diffs.std(1)


def calibrate(store, train, calib, anchors, u, h):
    train_rates, calib_rates = human_rates(train), human_rates(calib)
    out = {}
    for k, name in enumerate(REGIMES):
        ordered = [r for r in calib if pair_regime(r) == k and r["label"] != "both_bad"]
        logit = np.array([(u[r["clip_a"]] - u[r["clip_b"]]).mean() for r in ordered])
        targets = np.array([float(r["label"]) for r in ordered])
        require(len(targets) > 0, f"No calibration labels for {name}")
        temp = fit_temperature(logit, targets)
        refs = [r["clip_id"] for r in anchors[name]]
        require(len(refs) > 1 and all(store.meta[c]["split"] == "reference" and store.regime[c] == k
                                     for c in refs), "Invalid reference bank")
        ref_u = np.stack([u[c] for c in refs])
        bank_ids = sorted(set(refs) | {c for c, v in train_rates.items() if v >= .70 and store.regime[c] == k})
        bank = np.stack([h[c] for c in bank_ids])
        accepted = [c for c, v in calib_rates.items() if v >= .70 and store.regime[c] == k]
        require(accepted, f"No calibration clips with human win rate >= 0.70 for {name}")
        tau = float(np.quantile([support_distance(h[c], bank) for c in accepted], .95))
        # The lower reference quantile excludes self-comparisons.
        ref_q = [sigmoid(reference_lcb(row, np.delete(ref_u, j, axis=0))/temp).mean()
                 for j, row in enumerate(ref_u)]
        q_min = float(np.clip(np.quantile(ref_q, .05), 1e-8, 1-1e-8))
        out[k] = dict(T_k=temp, q_k_min=q_min, m_cap_k=float(temp * np.log(q_min/(1-q_min))),
                      tau_k=tau, reference_ids=refs, reference_utilities=ref_u, bank_ids=bank_ids,
                      H_src_k=bank, calibration_pairs=len(ordered), accepted_calib_clips=len(accepted))
    return out


def detection_values(clip, store, u, h, params):
    p = params[store.regime[clip]]
    lcb = reference_lcb(u[clip], p["reference_utilities"])
    distance = support_distance(h[clip], p["H_src_k"])
    d_ood = max(0., distance-p["tau_k"])
    q = float(sigmoid(lcb / p["T_k"]).mean())
    margin = float(lcb.mean()) - d_ood
    return dict(m_j=margin, m_capped=min(p["m_cap_k"], margin), q_lcb=q,
                D_j=max(0., p["q_k_min"]-q) + d_ood, std_e=float(u[clip].std()),
                support_distance=distance, d_ood=d_ood, negative_margin=-margin)


def ood_evaluation(store, test, u, h, params):
    _, clean = ood_sources(store)
    corrupt = [c for c,r in store.corrupt.items() if r["split"] == "test"]
    both_bad = sorted({r[key] for r in test if r["label"] == "both_bad" for key in ("clip_a", "clip_b")})
    groups = dict(clean=clean, both_bad=both_bad, combined=corrupt)
    groups.update({kind:[c for c in corrupt if store.corrupt[c]["corruption"] == kind] for kind in KINDS})
    ids = [c for c in store.originals if store.meta[c]["split"] == "test"] + corrupt
    values = {c:detection_values(c, store, u, h, params) for c in ids}
    auc = {}
    for kind in ("combined", *KINDS):
        auc[kind] = {metric:auroc([values[c][metric] for c in clean], [values[c][metric] for c in groups[kind]])
                     for metric in ("negative_margin", "std_e", "d_ood", "support_distance")}
    return dict(counts={s:len(v) for s,v in groups.items()}, auroc=auc, scores=values), groups


def diagnostics(path, metrics, groups):
    # The extraction venv can omit plotting extras already installed for its base interpreter.
    # Resolve them only during rendering, with venv packages retaining import priority.
    from importlib.util import find_spec
    if find_spec("matplotlib") is None:
        import site
        import sys
        import sysconfig
        base = sysconfig.get_path("purelib", vars={"base": sys.base_prefix, "platbase": sys.base_prefix})
        sys.path.extend(p for p in (base, site.getusersitepackages()) if Path(p).is_dir() and p not in sys.path)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flatten()
    test = metrics["test"]
    pos = np.arange(3)
    axes[0].bar(pos-.18, [metrics["loeo"][dog]["test"]["binary"]["accuracy"] for dog in DOGS],
                .36, label="Leave one robot out", color="#317d81")
    axes[0].bar(pos+.18, [test["per_robot"][d]["accuracy"] for d in DOGS], .36, label="Full ensemble", color="#dc945d")
    axes[0].set(xticks=pos, xticklabels=["Go2", "Barkour vB", "Go1"], ylim=(0, 1), ylabel="Binary accuracy")
    axes[0].legend()
    values = metrics["ood"]["scores"]
    categories = [s for s in ("clean", "both_bad", *KINDS) if groups[s]]
    axes[1].boxplot([[values[c]["m_j"] for c in groups[s]] for s in categories])
    axes[1].set(xticks=np.arange(len(categories))+1, xticklabels=[s.replace("_", "\n") for s in categories],
                ylabel="Pessimistic margin")
    for s in ("clean", "combined"):
        axes[2].scatter([values[c]["std_e"] for c in groups[s]], [values[c]["d_ood"] for c in groups[s]],
                        alpha=.65, s=22, label="Clean" if s == "clean" else "Corrupted")
    axes[2].set(xlabel="Ensemble standard deviation", ylabel="Support distance beyond radius")
    axes[2].legend()
    axes[3].plot([0,1], [0,1], "--", color="0.6")
    for s in ("before", "after"):
        bins = test[s]["bins"]
        axes[3].plot([b["predicted"] for b in bins], [b["observed"] for b in bins], "o-", label=s.capitalize())
    axes[3].set(xlim=(0,1), ylim=(0,1), xlabel="Predicted P(A wins)", ylabel="Observed A vote fraction")
    axes[3].legend()
    for ax, title in zip(axes, ("Cross-embodiment generalization", "Test clip margins",
                                 "Held-out corruption detection", "Calibration reliability")):
        ax.set_title(title)
    fig.suptitle("Quadruped M4-v2" + ("  |  reduced-grid smoke test" if metrics["smoke_test"] else ""))
    fig.savefig(path, dpi=120 if metrics["smoke_test"] else 220)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16, help="Preference pairs per optimizer step")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--loeo-members", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    smoke = args.smoke_test
    device = torch.device("cpu" if smoke else "cuda:0")
    if not smoke and not torch.cuda.is_available():
        parser.error("The full video/training pipeline requires cuda:0")
    torch.set_num_threads(2 if smoke else min(8, torch.get_num_threads()))
    if min(args.epochs, args.patience, args.batch_size, args.loeo_members) < 1:
        parser.error("epochs, patience, batch size and LOEO member count must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    epochs, batch = (2, 4) if smoke else (args.epochs, args.batch_size)
    infer_batch = 64 if smoke else 32
    out = Path(tempfile.mkdtemp(prefix="quadruped_v3_smoke_")) if smoke else DATA/"models/quadruped_reward_v3"
    out.mkdir(exist_ok=True, parents=True)
    report = json.loads((EXPORT/"quadruped_audit_report_v3.json").read_text(encoding="utf-8"))
    for name, digest in report["export_sha256"].items():
        require(sha256(EXPORT/name) == digest, f"Audit checksum mismatch for {name}")
    for path in (INDEX, MASKS):
        require(sha256(path) == report["input_sha256"][path.name], f"Audited input changed: {path}")
    store = ClipStore(device, smoke)
    cache_status = load_ood(store, smoke)
    store.finalize_bank()
    bank_device = f"{store.z_bank.device} (pinned)" if store.z_bank.is_pinned() else str(store.z_bank.device)
    print(f"[Data] ood_cache={cache_status} z_bank={tuple(store.z_bank.shape)} "
          f"m_bank={tuple(store.m_bank.shape)} zbar_bank={tuple(store.zbar_bank.shape)} device={bank_device} "
          f"footprint={store.bank_bytes / 1024**3:.3f} GiB", flush=True)

    def split_rows(split):
        rows = read_jsonl(EXPORT/f"quadruped_{split}_v3.jsonl")
        require(all(r["split"] == split and all(store.meta[r[key]]["split"] == split
                    for key in ("clip_a", "clip_b")) for r in rows), f"Wrong {split} endpoint")
        store.contextualize(rows)
        return rows
    train, test = split_rows("train"), split_rows("test")
    def fit(rows, size, seed, stage):
        members, histories = [], []
        for i in range(size):
            started = time.perf_counter()
            model, history = fit_member(store, rows, seed+i, epochs, batch, infer_batch, smoke, args.patience, args.lr)
            members.append(model)
            histories.append(history)
            print(f"[{stage} {i+1}/{size}] epochs={len(history['epochs'])} "
                  f"best_oob={history['best_oob_loss']:.4f} elapsed={time.perf_counter()-started:.2f}s",
                  flush=True)
        return members, histories
    metrics = dict(smoke_test=smoke, token_grid=list(store.z_bank.shape[1:]),
                   ood_mode="four_in_memory_tensor_corruptions" if smoke else "decoded_video",
                   train_pairs=len(train), loeo={})
    probe_ids = [c for c in store.originals if store.meta[c]["split"] in ("train", "test")]
    for i, dog in enumerate(DOGS):
        fold = [r for r in train if dog not in (r["embodiment_a"], r["embodiment_b"])]
        holdout = [r for r in test if r["embodiment_a"] == r["embodiment_b"] == dog]
        members, histories = fit(fold, 2 if smoke else args.loeo_members, args.seed + 100*(i+1), f"LOEO {dog}")
        u, h = ensemble_scores(members, store, probe_ids, infer_batch)
        metrics["loeo"][dog] = dict(train_pairs=len(fold), members=histories,
                                    test=evaluate_pairs(holdout, u, [1., 1.]), identity_probe=identity_probe(store, h))
        result = metrics["loeo"][dog]
        holdout_accuracy = result["test"]["binary"]["accuracy"]
        holdout_display = "n/a" if holdout_accuracy is None else f"{holdout_accuracy:.4f}"
        print(f"[LOEO {dog}] holdout_bin_acc={holdout_display} "
              f"probe_acc={result['identity_probe']['accuracy']:.4f}", flush=True)
        del members
    members, histories = fit(train, 2 if smoke else 5, args.seed, "Final")
    metrics["final_members"] = histories
    calib = split_rows("calib")
    anchors = json.loads((EXPORT/"quadruped_reference_anchors_v3.json").read_text(encoding="utf-8"))
    source = [c for c in store.meta if store.meta[c]["split"] != "test" and c not in store.corrupt]
    u, h = ensemble_scores(members, store, source, infer_batch)
    params = calibrate(store, train, calib, anchors, u, h)
    metrics["calibration"] = {REGIMES[k]:{key:v for key,v in p.items() if key not in
                              ("reference_utilities", "H_src_k", "bank_ids", "reference_ids")} for k,p in params.items()}
    test_ids = [c for c,r in store.meta.items() if r["split"] == "test"]
    u, h = ensemble_scores(members, store, test_ids, infer_batch)
    metrics["test"] = evaluate_pairs(test, u, [params[k]["T_k"] for k in range(2)])
    metrics["ood"], groups = ood_evaluation(store, test, u, h, params)
    bundle = dict(format_version=3, smoke_test=smoke, token_grid=metrics["token_grid"], robots=DOGS,
                  regimes=REGIMES, pre_normed_input=True, gamma_p=.5, beta_unc=1., eta_ood=1., support_knn=5,
                  member_seeds=[item["seed"] for item in histories],
                  members=[{k:v.detach().cpu() for k,v in model.state_dict().items()} for model in members],
                  calibration={REGIMES[k]:{key:torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                               for key,v in p.items()} for k,p in params.items()},
                  audit_sha256=sha256(EXPORT/"quadruped_audit_report_v3.json"))
    with tempfile.TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        model_file = stage/"quadruped_m4v2_ensemble_v3.pt"
        torch.save(bundle, model_file)
        if smoke:
            restored = torch.load(model_file, weights_only=True, map_location="cpu")
            members[0].load_state_dict(restored["members"][0], strict=True)
            require(len(restored["members"]) == 2 and len(restored["calibration"]) == 2, "Invalid smoke bundle")
        diagnostics(stage/"quadruped_training_diagnostics_v3.png", metrics, groups)
        metrics["elapsed_seconds"] = round(time.perf_counter()-STARTED, 3)
        (stage/"training_metrics_v3.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
        for p in stage.iterdir():
            p.replace(out/p.name)
    print(json.dumps(dict(output=str(out), smoke_test=smoke, elapsed_seconds=metrics["elapsed_seconds"],
                          members=len(members), epochs=epochs, loeo_folds=len(metrics["loeo"]),
                          last_train_losses=[v["epochs"][-1]["loss"] for v in histories],
                          calibration=metrics["calibration"], ood_counts=metrics["ood"]["counts"],
                          binary_test=metrics["test"]["binary"]), indent=2))


if __name__ == "__main__":
    main()
