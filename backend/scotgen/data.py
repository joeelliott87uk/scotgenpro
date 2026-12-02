"""
The data loader: training reads a frozen dataset from Data Hearth.

A frozen dataset is a list (manifest.json) of prepared photos. Each photo has
its caption's text states and, at full, half and quarter size, a latent from
the frozen codec with DINOv2 features on the same grid.

Every micro-batch is one kind of view:
  * a whole picture, at the largest stored size that fits the tier's token
    budget (so the model learns composition), or
  * a crop at full resolution (so it learns fine detail).
Photos scored as soft are used from half (or quarter) size down, where the
detail they have is real; they are never shown at full size. Views in one batch share a shape, so photos are
grouped by shape and a batch is drawn from one group.

Latents are normalised with the per-channel mean and spread measured during
preparation: z = (raw - mean) / spread. Generation must undo this before
decoding.

    python -m scotgen.data --self-test
"""

import argparse
import json
import math
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

FORMAT = 2
WHOLE_SHARE = 0.6               # of the batches a tier could serve either way, how many are whole pictures
EPSILON = 1e-6
FETCH_AT_ONCE = max(1, int(os.environ.get("DATASET_FETCH_AT_ONCE", "64")))     # dataset files downloaded at the same time
NEAR_WHOLE = 1.3                # a picture up to this much over a tier's budget is trimmed to fit, not skipped


def fetch_dataset(version, folder, client=None, log=print, only=None, take=None):
    """
    Download a frozen dataset from R2 into `folder` (skipping files already there).
    `only`: a set of photo ids to keep (a LoRA learns from a few photos, not the whole dataset).
    `take`: keep just this many, spread evenly through the list (the memorising test needs a handful, any handful).
    """
    from scotgen.storage import r2_client
    client = client or r2_client()
    bucket = os.environ.get("R2_BUCKET_DATA")
    prefix = os.environ.get("R2_PREFIX", "scotgen").strip("/")
    if client is None or not bucket:
        raise SystemExit("R2 is not configured on this machine, so the dataset cannot be fetched.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    manifest_path = folder / "manifest.json"
    client.download_file(bucket, f"{prefix}/data/datasets/v{int(version)}/manifest.json", str(manifest_path))
    manifest = json.loads(manifest_path.read_text())
    if only is not None:
        manifest["photos"] = [photo for photo in manifest["photos"] if photo["id"] in only]
        if not manifest["photos"]:
            raise SystemExit(f"None of the chosen photos are in dataset v{version}.")

    if take and len(manifest["photos"]) > take:
        every = len(manifest["photos"]) / take
        manifest["photos"] = [manifest["photos"][int(index * every)] for index in range(take)]

    wanted = []
    for photo in manifest["photos"]:
        if not photo.get("folder") or not photo.get("scales"):
            raise SystemExit(f"Photo {photo['id']} was prepared in an older layout. Delete this dataset "
                             f"version, let the photo be prepared again, and freeze a new one.")
        # A corrected caption is stored beside the first one under its own name, so a version
        # frozen earlier still reads the words it was frozen with.
        for name in [photo.get("text", "text")] + [f"s{scale}" for scale in photo["scales"]]:
            target = folder / f"{photo['id']:07d}" / f"{name}.pt"
            if not target.exists():
                wanted.append((f"{photo['folder']}{name}.pt", target))

    def get(job):
        key, target = job
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        client.download_file(bucket, key, str(partial))
        partial.replace(target)                     # a file only appears once it is complete

    if wanted:
        log(f"Fetching {len(wanted)} files for dataset v{version}, {FETCH_AT_ONCE} at a time...")
        began, done, size = time.time(), 0, 0
        with ThreadPoolExecutor(FETCH_AT_ONCE) as pool:
            for target in pool.map(lambda job: (get(job), job[1])[1], wanted):
                done += 1
                size += target.stat().st_size
                # Said as it goes: a long fetch that prints nothing looks like a frozen card, to the owner and to Guardian.
                if done % max(1, len(wanted) // 20) == 0 or done == len(wanted):
                    spent = max(time.time() - began, 0.001)
                    left = (len(wanted) - done) * spent / done
                    log(f"  {done:,} of {len(wanted):,} files, {size / 1024 ** 3:.1f} GB at {size / 1024 ** 2 / spent:.0f} MB a second"
                        + (f", about {left / 60:.0f} minutes left" if done < len(wanted) else f", in {spent / 60:.1f} minutes"))
    return manifest


class PhotoSource:
    """Serves training and validation batches from a frozen dataset on local disk."""

    def __init__(self, manifest, folder, tiers, mix, patch=2, text_dim=2560,
                 whole_share=WHOLE_SHARE, validation_limit=32, cache=24, log=print,
                 reference_share=0.0, reference_count=4, reference_side=16, short_caption_share=0.0):
        if manifest.get("format") != FORMAT:
            raise SystemExit("This dataset was frozen in an older layout. Freeze a new version.")
        statistics = manifest.get("latent_statistics")
        if not statistics:
            raise SystemExit("The dataset has no latent statistics. Prepare photos, then freeze again.")
        self.folder, self.patch, self.version = Path(folder), patch, manifest.get("version")
        self.mean = torch.tensor(statistics["mean"], dtype=torch.float32).view(-1, 1, 1)
        self.spread = torch.tensor(statistics["std"], dtype=torch.float32).view(-1, 1, 1).clamp_min(EPSILON)
        self.whole_share = whole_share
        self.null_text = torch.zeros(1, 1, text_dim)
        self._cache, self._cache_size = OrderedDict(), cache
        # Reference images: in this share of batches each photo is joined by up to
        # `reference_count` small clean pictures (reference_side x reference_side tokens).
        self.reference_share, self.reference_count = float(reference_share), int(reference_count)
        self.reference_side = int(reference_side)
        # Short prompts: this share of captions is cut to its opening part, so the model
        # also learns from the kind of brief prompt a person types.
        self.short_caption_share = float(short_caption_share)

        photos = manifest["photos"]
        self.training = [photo for photo in photos if photo["split"] == "train"]
        self.held_out = [photo for photo in photos if photo["split"] == "validation"][:validation_limit]
        if not self.training:
            raise SystemExit("The dataset has no training photos.")

        # tier -> token budget (a tier is named by the side of a square latent crop).
        self.budgets = {name: (side // patch) ** 2 for name, side in tiers.items()}
        # (tier, "whole" | "crop") -> {(scale, rows, columns): [photo indices]}
        self.groups, self.members = {}, {}
        for name, budget in self.budgets.items():
            for kind in ("whole", "crop"):
                shapes = {}
                for index, photo in enumerate(self.training):
                    view = self.view_for(photo, budget, kind)
                    if view is not None:
                        shapes.setdefault(view, []).append(index)
                if shapes:
                    self.groups[(name, kind)] = shapes
                    self.members[(name, kind)] = sorted(i for group in shapes.values() for i in group)

        usable = [name for name in tiers if (name, "whole") in self.groups or (name, "crop") in self.groups]
        weights = [float(mix.get(name, 0.0)) for name in usable]
        if not usable or sum(weights) <= 0:
            usable = usable or list(tiers)
            weights = [1.0] * len(usable)
        self.tier_names, self.tier_weights = usable, torch.tensor(weights)
        self._validation = None

        # Photos that show the same subject (a "set", when the dataset names them) are each
        # other's references. A photo in no set is its own: another view of the same picture.
        self.sets = {}
        for index, photo in enumerate(self.training):
            if photo.get("set"):
                self.sets.setdefault(photo["set"], []).append(index)
        self.can_reference = [index for index, photo in enumerate(self.training)
                              if self.reference_view(photo) is not None]
        if self.reference_share > 0 and not self.can_reference:
            log("  references: no photo is large enough to cut a reference from, so none are used.")
            self.reference_share = 0.0

        log(f"Dataset v{self.version}: {len(self.training)} training photos, "
            f"{len(self.held_out)} held out for validation.")
        for name in tiers:
            whole = len(self.members.get((name, "whole"), []))
            crop = len(self.members.get((name, "crop"), []))
            note = "" if name in usable else "  (no photo is large enough: tier not used)"
            log(f"  tier {name}: {self.budgets[name]:>6} tokens | whole pictures from {whole} photos, "
                f"detail crops from {crop}{note}")

    # ---- which view a photo offers at a budget ----
    @staticmethod
    def scales_of(photo):
        """{scale: (rows, columns)} the trainer may use, largest picture first."""
        scales = {int(scale): tuple(grid) for scale, grid in photo["scales"].items()}
        first = int(photo.get("from_scale") or (2 if photo.get("soft") else 1))
        kept = {scale: grid for scale, grid in scales.items() if scale >= first}
        # A soft photo is used from half or quarter size down. If it was too small to be
        # stored that small, its smallest stored size is the best there is.
        return dict(sorted((kept or {max(scales): scales[max(scales)]}).items()))

    def view_for(self, photo, budget, kind):
        """(scale, rows, columns) of the view, in tokens, or None if the photo cannot give one."""
        scales = self.scales_of(photo)
        if kind == "whole":
            for scale, (rows, columns) in scales.items():
                if rows * columns > budget * NEAR_WHOLE:
                    continue
                if rows * columns > budget:         # a little too big: trim the edges to fit
                    shrink = math.sqrt(budget / (rows * columns))
                    rows, columns = int(rows * shrink), int(columns * shrink)
                rows, columns = rows // 2 * 2, columns // 2 * 2
                # A picture far smaller than the budget belongs to a smaller tier.
                return (scale, rows, columns) if rows * columns * 3 > budget and rows and columns else None
            return None
        scale, (rows, columns) = next(iter(scales.items()))
        if rows * columns < budget * 1.2:
            return None                             # not enough picture to crop from
        height = min(rows, int(math.sqrt(budget * rows / columns))) // 2 * 2
        if not height:
            return None
        width = min(columns, budget // height) // 2 * 2
        return (scale, height, width) if width else None

    # ---- reading files ----
    def part(self, photo, name):
        key = (photo["id"], name)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        value = torch.load(self.folder / f"{photo['id']:07d}" / f"{name}.pt", map_location="cpu")
        self._cache[key] = value
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return value

    # ---- references ----
    def reference_view(self, photo):
        """The stored size a reference is cut from: the smallest one (most of the picture) that is big enough."""
        side = self.reference_side
        fits = [scale for scale, (rows, columns) in self.scales_of(photo).items()
                if rows >= side and columns >= side]
        return max(fits) if fits else None

    def reference_from(self, photo):
        """One clean reference [C, side*p, side*p] cut at random from a photo, normalised like a target."""
        scale, side, p = self.reference_view(photo), self.reference_side, self.patch
        latent = self.part(photo, f"s{scale}")["latent"]
        rows, columns = latent.shape[-2] // p, latent.shape[-1] // p
        top = int(torch.randint(rows - side + 1, ()))
        left = int(torch.randint(columns - side + 1, ()))
        cut = latent[:, top * p:(top + side) * p, left * p:(left + side) * p].float()
        return (cut - self.mean) / self.spread

    def references_for(self, indices, count):
        """
        [B, count, C, h, w] references and a [B, count] mask for these training photos.
        Each comes from another photo of the same set where there is one, else from the
        photo itself. Slots are left empty at random so the model learns to work with
        any number of references, including none.
        """
        side = self.reference_side * self.patch
        channels = self.mean.shape[0]
        references = torch.zeros(len(indices), count, channels, side, side)
        mask = torch.zeros(len(indices), count, dtype=torch.bool)
        for row, index in enumerate(indices):
            mates = [other for other in self.sets.get(self.training[index].get("set"), [])
                     if other != index and self.reference_view(self.training[other]) is not None]
            own = self.reference_view(self.training[index]) is not None
            for slot in range(count):
                if float(torch.rand(())) < 0.2 or not (mates or own):
                    continue                        # an empty slot
                source = mates[int(torch.randint(len(mates), ()))] if mates else index
                references[row, slot] = self.reference_from(self.training[source])
                mask[row, slot] = True
        return references, mask

    def build(self, photos, view, origins=None, with_features=True, shorten=False):
        """A batch of the same view cut from each photo. origins: [(top, left)] in tokens, or random."""
        scale, rows, columns = view
        p = self.patch
        latents, features, texts, tops, lefts = [], [], [], [], []
        for position, photo in enumerate(photos):
            stored = self.part(photo, f"s{scale}")
            full_rows, full_columns = stored["dino"].shape[:2]
            if origins is None:
                top = int(torch.randint(full_rows - rows + 1, ()))
                left = int(torch.randint(full_columns - columns + 1, ()))
            else:
                top, left = origins[position]
            latent = stored["latent"][:, top * p:(top + rows) * p, left * p:(left + columns) * p].float()
            latents.append((latent - self.mean) / self.spread)
            if with_features:
                crop = stored["dino"][top:top + rows, left:left + columns].float()
                features.append(crop.reshape(rows * columns, -1))
            text = self.part(photo, photo.get("text", "text"))["text"].float()
            if shorten and self.short_caption_share > 0 and float(torch.rand(())) < self.short_caption_share:
                # The text encoder reads left to right, so the first part of a caption's states
                # is exactly what a caption ending there would give. Captions open with the shot
                # and the subject, so a prefix is a natural short prompt.
                keep = int(text.shape[0] * (0.12 + 0.5 * float(torch.rand(()))))
                text = text[:max(keep, min(8, text.shape[0]))]
            texts.append(text)
            tops.append(top)
            lefts.append(left)

        longest = max(text.shape[0] for text in texts)
        batch = {
            "latents": torch.stack(latents),
            "dino": torch.stack(features) if with_features else None,
            "row_offset": torch.tensor(tops), "col_offset": torch.tensor(lefts),
            "scale": torch.full((len(photos),), float(scale)),
        }
        if all(text.shape[0] == longest for text in texts):
            batch["text"] = torch.stack(texts)
        else:
            padded = torch.zeros(len(texts), longest, texts[0].shape[1])
            mask = torch.zeros(len(texts), longest, dtype=torch.bool)
            for row, text in enumerate(texts):
                padded[row, :text.shape[0]] = text
                mask[row, :text.shape[0]] = True
            batch["text"], batch["text_mask"] = padded, mask
        return batch

    # ---- the interface the trainer uses ----
    def set_mix(self, mix):
        """Change how often each view size is drawn (the trainer leans to small views at the start of a run)."""
        weights = [float(mix.get(name, 0.0)) for name in self.tier_names]
        if sum(weights) > 0:
            self.tier_weights = torch.tensor(weights)

    def train_batch(self, batch_tokens=0):
        tier = self.tier_names[int(torch.multinomial(self.tier_weights, 1))]
        has_whole, has_crop = (tier, "whole") in self.groups, (tier, "crop") in self.groups
        whole = has_whole and (not has_crop or float(torch.rand(())) < self.whole_share)
        kind = "whole" if whole else "crop"

        members = self.members[(tier, kind)]
        first = members[int(torch.randint(len(members), ()))]
        view = self.view_for(self.training[first], self.budgets[tier], kind)
        mates = self.groups[(tier, kind)][view]
        # The caption rides in the same sequence as the picture, so it uses card memory
        # like picture tokens do, and every caption in a batch is padded to the longest.
        # A photo is added only while pictures plus padded captions stay inside the budget.
        picture = view[1] * view[2]
        # References ride in the sequence too: each is reference_side squared more tokens per photo.
        count = 0
        if self.reference_share > 0 and float(torch.rand(())) < self.reference_share:
            count = 1 + int(torch.randint(self.reference_count, ()))
            while count and picture + count * self.reference_side ** 2 + self.caption_tokens(first) > batch_tokens:
                count -= 1                          # a big view leaves room for fewer
        picture += count * self.reference_side ** 2
        chosen, longest = [first], self.caption_tokens(first)
        others = [index for index in mates if index != first]
        for position in torch.randperm(len(others)).tolist():
            other = others[position]
            longer = max(longest, self.caption_tokens(other))
            if (len(chosen) + 1) * (picture + longer) > batch_tokens:
                break
            chosen.append(other)
            longest = longer
        batch = self.build([self.training[index] for index in chosen], view, shorten=True)
        if count:
            batch["references"], batch["reference_mask"] = self.references_for(chosen, count)
        return batch

    def caption_tokens(self, index):
        """How many text tokens a training photo's caption has (from the dataset list, else the file)."""
        photo = self.training[index]
        if not photo.get("text_tokens"):
            photo["text_tokens"] = int(self.part(photo, photo.get("text", "text"))["text"].shape[0])
        return photo["text_tokens"]

    def validation_batches(self):
        """Held-out photos as whole pictures at the smallest tier that shows them, one per batch."""
        if self._validation is None:
            budgets = sorted(self.budgets.values())
            batches = []
            for photo in self.held_out:
                view = next((v for v in (self.view_for(photo, budget, "whole") for budget in budgets)
                             if v is not None), None)
                if view is not None:
                    batches.append(self.build([photo], view, origins=[(0, 0)], with_features=False))
            self._validation = batches
        return self._validation

    def native_validation_batches(self, most=8):
        """
        A few held-out photos at the size this stage is ABOUT: a crop from the largest stored size of each, as big as
        the largest tier in use, taken from the middle so it is the same crop every time. The quick check above shows
        every held-out photo small, which says the model is learning; it cannot say whether fine detail at full size
        has got better. This one can. It is a handful of photos, because each is far more work than a small one.
        Returns (batches, how they were chosen), or ([], None) where no held-out photo is big enough.
        """
        if getattr(self, "_native", None) is None:
            budget, batches, used = max(self.budgets.values()), [], []
            for photo in self.held_out:
                if len(batches) >= most:
                    break
                view = self.view_for(photo, budget, "crop")
                if view is None:
                    continue                        # not enough picture at full size to cut this from
                scale, rows, columns = view
                full_rows, full_columns = self.scales_of(photo)[scale]
                origin = ((full_rows - rows) // 2, (full_columns - columns) // 2)
                batches.append(self.build([photo], view, origins=[origin], with_features=False))
                used.append([photo["id"], scale, rows, columns])
            self._native = (batches, {"kind": "native", "budget": budget, "views": used} if batches else None)
        return self._native

    def validation_identity(self, kind="quick", views=None):
        """
        What a validation figure was measured ON, as a short name: which held-out photos, in which units, shown how.
        Two figures can be compared only if this is the same for both. It does not change when more photos are added
        to train on; it does change if the held-out photos, the latent units or the way they are shown change.
        """
        import hashlib
        import json as _json
        said = {"kind": kind, "photos": [photo["id"] for photo in self.held_out], "mean": [round(float(x), 6) for x in self.mean.flatten()],
                "spread": [round(float(x), 6) for x in self.spread.flatten()], "budgets": sorted(self.budgets.values()),
                "views": views, "timesteps": [0.2, 0.5, 0.8], "seed": 1234, "measure": "flow loss, mean squared error"}
        return hashlib.sha1(_json.dumps(said, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_r2(cls, version, cache_folder, tiers, mix, only=None, all_training=False, take=None, **options):
        folder = Path(cache_folder) / f"v{int(version)}"
        manifest = fetch_dataset(version, folder, log=options.get("log", print), only=only, take=take)
        if all_training:                            # a handful of photos has none to spare for validation
            for photo in manifest["photos"]:
                photo["split"] = "train"
        return cls(manifest, folder, tiers, mix, **options)


# ============================================================
# SELF-TEST (a tiny dataset written to disk, then real trainer steps on it)
# ============================================================

def write_test_dataset(folder, text_dim=128, feature_dim=128, channels=64):
    """Photos whose latents and features carry their own position, so crops can be checked."""
    folder = Path(folder)

    def photo(photo_id, rows, columns, split, soft=False, words=5):
        grids = {}
        for scale in (1, 2, 4):
            r, c = rows // scale, columns // scale
            if min(r, c) < 4:
                break
            grids[str(scale)] = [r, c]
            where = torch.arange(r * 2).view(1, -1, 1) * 1000 + torch.arange(c * 2).view(1, 1, -1)
            latent = where.repeat(channels, 1, 1).float() + scale * 0.25          # value = row*1000 + column
            tokens = (torch.arange(r).view(-1, 1) * 1000 + torch.arange(c).view(1, -1)).float()
            (folder / f"{photo_id:07d}").mkdir(parents=True, exist_ok=True)
            # Kept at full precision here so the position codes stay exact.
            torch.save({"latent": latent, "dino": tokens.unsqueeze(-1).repeat(1, 1, feature_dim)},
                       folder / f"{photo_id:07d}" / f"s{scale}.pt")
        torch.save({"text": torch.full((words, text_dim), float(photo_id)).half(), "caption": "x"},
                   folder / f"{photo_id:07d}" / "text.pt")
        return {"id": photo_id, "folder": f"p/{photo_id}/", "split": split, "group": None, "feeds": "4k",
                "frame": [columns * 32, rows * 32], "scales": grids, "text_tokens": words,
                "from_scale": 2 if soft else 1}

    photos = [photo(1, 24, 32, "train"), photo(2, 24, 32, "train", words=7), photo(3, 24, 32, "train"),
              photo(4, 32, 24, "train"), photo(5, 24, 32, "train", soft=True),
              photo(6, 8, 12, "train"), photo(7, 24, 32, "validation"), photo(8, 32, 24, "validation")]
    manifest = {"format": FORMAT, "version": 1, "photos": photos,
                "latent_statistics": {"count": 1, "mean": [10.0] * channels, "std": [2.0] * channels}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def self_test():
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        manifest = write_test_dataset(folder)
        # Budgets: XS 100 tokens, S 256, M 784.
        tiers, mix = {"XS": 20, "S": 32, "M": 56, "XL": 400}, {"XS": 0.4, "S": 0.4, "M": 0.2, "XL": 0.5}
        lines = []
        source = PhotoSource(manifest, folder, tiers, mix, text_dim=128, log=lines.append)
        print("\n".join(lines))
        assert "XL" not in source.tier_names and "not used" in lines[-1]
        assert len(source.training) == 6 and len(source.held_out) == 2

        # Which view each photo offers. Photo 1 is 24 x 32 tokens (768), 12 x 16 at half, 6 x 8 at quarter.
        one, soft, small = source.training[0], source.training[4], source.training[5]
        assert source.view_for(one, 784, "whole") == (1, 24, 32)
        assert source.view_for(one, 256, "whole") == (2, 12, 16)
        assert source.view_for(one, 100, "whole") == (4, 6, 8)
        assert source.view_for(one, 256, "crop") == (1, 12, 20)          # same shape as the picture, 240 tokens
        assert source.view_for(one, 784, "crop") is None                 # nothing left to crop from
        # A picture slightly over a budget is trimmed at the edges rather than skipped.
        assert source.view_for(one, 640, "whole") == (1, 20, 28)
        # A very soft photo is only used from quarter size.
        very_soft = {**one, "from_scale": 4}
        assert source.view_for(very_soft, 784, "whole") is None and source.view_for(very_soft, 100, "whole") == (4, 6, 8)
        # One too small to have been stored at half size is used as it is.
        assert PhotoSource.scales_of({"scales": {"1": [8, 12]}, "from_scale": 2}) == {1: (8, 12)}
        # A soft photo is never used at full size, for whole pictures or crops.
        assert source.view_for(soft, 784, "whole") is None and source.view_for(soft, 256, "whole") == (2, 12, 16)
        assert source.view_for(soft, 100, "crop") == (2, 8, 12)
        # A small photo (8 x 12 = 96 tokens) is a whole picture at XS and too small for M.
        assert source.view_for(small, 100, "whole") == (1, 8, 12) and source.view_for(small, 784, "whole") is None

        torch.manual_seed(0)
        seen_kinds, seen_batches = set(), set()
        for _ in range(300):
            batch = source.train_batch(batch_tokens=512)
            count, channels, height, width = batch["latents"].shape
            rows, columns = height // 2, width // 2
            assert channels == 64 and batch["dino"].shape == (count, rows * columns, 128)
            assert count * rows * columns <= 784 and (count == 1 or count * rows * columns <= 512)
            # Captions count against the budget too, at the length they are padded to.
            assert count == 1 or count * (rows * columns + batch["text"].shape[1]) <= 512
            scale = float(batch["scale"][0])
            for i in range(count):
                top, left = int(batch["row_offset"][i]), int(batch["col_offset"][i])
                # Undo the normalisation: the corner value says where the view was cut from.
                corner = batch["latents"][i, 0, 0, 0] * 2.0 + 10.0 - scale * 0.25
                assert abs(float(corner) - (top * 2 * 1000 + left * 2)) < 0.6, (corner, top, left)
                # The features come from exactly the same place as the latent.
                assert float(batch["dino"][i, 0, 0]) == top * 1000 + left
                assert float(batch["dino"][i, -1, 0]) == (top + rows - 1) * 1000 + left + columns - 1
            if "text_mask" in batch:
                lengths = batch["text_mask"].sum(1).tolist()
                assert set(lengths) <= {5, 7} and len(set(lengths)) == 2
                assert float(batch["text"][batch["text_mask"].logical_not()].abs().sum()) == 0
            seen_kinds.add((scale, rows, columns))
            seen_batches.add(count)
        assert {(4.0, 6, 8), (2.0, 12, 16), (1.0, 24, 32), (1.0, 12, 20), (1.0, 8, 12)} <= seen_kinds, seen_kinds
        assert max(seen_batches) > 1, "photos of the same shape were never batched together"

        held = source.validation_batches()
        assert len(held) == 2 and held[0]["dino"] is None and held is source.validation_batches()

        # The check at full size: a crop from the middle of each held-out photo's LARGEST stored size, as big as the
        # largest tier in use; the same crop every time. The quick check above shows the same photos small.
        assert source.native_validation_batches() == ([], None)                 # these photos are no bigger than the largest tier here
        detail = PhotoSource(manifest, folder, {"XS": 20, "S": 32}, {"XS": 0.5, "S": 0.5}, text_dim=128, log=lambda line: None)
        native, chosen = detail.native_validation_batches()
        quick = detail.validation_batches()
        assert len(native) >= 1 and chosen["kind"] == "native" and chosen["budget"] == 256
        for photo_id, scale, rows, columns in chosen["views"]:
            assert scale == 1 and rows * columns <= 256                         # the largest stored size, never a shrunk one
        assert native is detail.native_validation_batches()[0]                  # the same ones each time
        # What a figure was measured on has a name. The quick and the full-size checks have different names; adding
        # photos to train on changes neither; different latent units or held-out photos change both.
        name = detail.validation_identity("quick")
        assert name != detail.validation_identity("native", chosen["views"]) and name == detail.validation_identity("quick")
        more = PhotoSource({**manifest, "photos": manifest["photos"] + [{**manifest["photos"][0], "id": 99, "split": "train"}]},
                           folder, {"XS": 20, "S": 32}, {"XS": 0.5, "S": 0.5}, text_dim=128, log=lambda line: None)
        assert more.validation_identity("quick") == name
        detail.mean = detail.mean + 0.25
        assert detail.validation_identity("quick") != name
        assert len(quick) == 2
        assert tuple(held[0]["latents"].shape) == (1, 64, 12, 16) and tuple(held[1]["latents"].shape) == (1, 64, 16, 12)
        assert float(held[0]["text"][0, 0, 0]) == 7.0                    # a held-out photo, not a training one
        print("VIEWS, CROPS AND BATCHES PASSED")

        # Real trainer steps on this dataset with the tiny model, including validation.
        from scotgen import train as trainer
        from scotgen.model import TINY
        cfg = trainer.TrainConfig(device="cpu", accumulation_steps=2, warmup_steps=2, stable_steps=50,
                                  checkpoint_every=2, validate_every=2, model_kwargs=dict(TINY),
                                  crop_tiers=tiers, crop_mix=mix, batch_tokens=256,
                                  run_dir=str(Path(folder) / "run"))
        records = trainer.train(cfg, source, steps=4, external=False)
        assert len(records) == 4 and all(math.isfinite(r["flow_loss"]) for r in records)
        assert "val_loss" in records[1] and math.isfinite(records[1]["val_loss"])

        # ---- reference images ----
        for photo in manifest["photos"][:2]:
            photo["set"] = "same-person"             # photos 1 and 2 show the same subject
        with_references = PhotoSource(manifest, folder, tiers, mix, text_dim=128, log=lambda line: None,
                                      reference_share=1.0, reference_count=3, reference_side=4)
        assert with_references.sets == {"same-person": [0, 1]}
        assert with_references.reference_view(one) == 4 and with_references.reference_view(small) == 2
        torch.manual_seed(0)
        counts, filled = set(), set()
        for _ in range(200):
            batch = with_references.train_batch(batch_tokens=512)
            size, _, height, width = batch["latents"].shape
            if "references" not in batch:
                continue                             # a view too big to leave room for any
            references, mask = batch["references"], batch["reference_mask"]
            slots = references.shape[1]
            assert references.shape == (size, slots, 64, 8, 8) and mask.shape == (size, slots)
            # Pictures, references and captions together stay inside the budget.
            each = (height // 2) * (width // 2) + slots * 16 + batch["text"].shape[1]
            assert size == 1 or size * each <= 512, (size, each)
            assert float(references[mask.logical_not()].abs().sum()) == 0          # an empty slot is zeros
            for value in references[mask][:, 0, 0, 0].tolist():
                # Normalised like a target; the test photos' values encode the stored size they came from.
                raw = value * 2.0 + 10.0
                assert min(abs(raw - int(raw) - offset) for offset in (0.25, 0.5, 0.0)) < 1e-3, raw     # quarter size adds 1.0
            counts.add(slots)
            filled.add(int(mask.sum(1).min()))
        assert counts == {1, 2, 3} and 0 in filled, (counts, filled)
        off = PhotoSource(manifest, folder, tiers, mix, text_dim=128, log=lambda line: None)
        assert all("references" not in off.train_batch(512) for _ in range(20))
        cfg.run_dir = str(Path(folder) / "run-references")
        records = trainer.train(cfg, with_references, steps=3, external=False)
        assert len(records) == 3 and all(math.isfinite(r["flow_loss"]) for r in records)
        print("\nREFERENCES PASSED")

        # ---- short prompts: a cut caption is the opening of the full one ----
        long_text = torch.arange(40).view(-1, 1).repeat(1, 128).half()
        torch.save({"text": long_text, "caption": "x"}, Path(folder) / "0000001" / "text.pt")
        brief = PhotoSource(manifest, folder, tiers, mix, text_dim=128, log=lambda line: None,
                            short_caption_share=1.0)
        lengths = set()
        for _ in range(60):
            text = brief.build([brief.training[0]], (4, 6, 8), shorten=True)["text"][0]
            assert torch.equal(text, long_text[:text.shape[0]].float())
            lengths.add(text.shape[0])
        assert min(lengths) >= 8 and max(lengths) <= 25 and len(lengths) > 5, lengths
        assert brief.build([brief.training[0]], (4, 6, 8))["text"].shape[1] == 40      # validation is never cut
        print("SHORT PROMPTS PASSED")
        print("\nDATA LOADER SELF-TEST PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        parser.print_help()
