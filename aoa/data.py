"""The five benchmarks as items: id, question, options (empty for open questions), fmt (the answer format shown to the
Reasoning Module), letters (option letters used by the answer key), mc (multiple choice with a separate option list), images
(base64), gold and category (for scoring only; the modules never see them).
MathVista, MathVision, WeMath and LogicVista are read from VLMEvalKit's TSV files; MMMU (validation) from Hugging Face."""
import ast
import base64
import glob
import io
import math
import os

from PIL import Image

LETTERS = "ABCDEFGHIJKLMNOP"
MAX_PIXELS = 1003520                    # images are downscaled to at most this many pixels


def _tsv(data_dir, name):
    import pandas as pd
    d = pd.read_csv(os.path.join(data_dir, f"{name}.tsv"), sep="\t", dtype=str, keep_default_na=False)
    by_index = dict(zip(d["index"], d["image"]))

    def images(v):
        if len(v) <= 64 and v in by_index:        # VLMEvalKit stores a repeated image as the index of the row that holds it
            v = by_index[v]
        return list(ast.literal_eval(v)) if v.startswith("[") else [v]
    return d.to_dict("records"), images


def mathvista(data_dir):
    rows, images = _tsv(data_dir, "MathVista_MINI")
    return [dict(id=r["index"], question=r["question"].strip(), options="", letters=[], mc=False,
                 fmt="<the correct option letter>" if r["question_type"] == "multi_choice" else "<the final answer>",
                 images=images(r["image"]), gold=r["answer"], category=r["category"]) for r in rows]


def mathvision(data_dir):
    rows, images = _tsv(data_dir, "MathVision")
    out = []
    for r in rows:
        choices = ast.literal_eval(r["choices"]) if r["choices"] else []
        out.append(dict(id=r["index"], question=r["question"].strip(), options="", letters=list(LETTERS[:len(choices)]), mc=False,
                        fmt="<the correct option letter>" if choices else "<the final answer: a number, expression or short phrase>",
                        images=images(r["image"]), gold=r["answer"], category=r["category"]))
    return out


def wemath(data_dir):
    rows, images = _tsv(data_dir, "WeMath")
    out = []
    for r in rows:
        letters = [c for c in "ABCDEFG" if str(r.get(c, "")).strip() not in ("", "nan")]
        out.append(dict(id=r["index"], question=r["question"].strip(), options="\n".join(f"{c}. {str(r[c]).strip()}" for c in letters),
                        letters=letters, mc=True, fmt="<the letter of the correct option>", images=images(r["image"]),
                        gold=r["answer"].strip(), category=r["key"]))
    return out


def logicvista(data_dir):
    rows, images = _tsv(data_dir, "LogicVista")
    return [dict(id=r["index"], question=r["question"].strip(), options="", letters=[], mc=False,
                 fmt="<the letter of the correct option (several letters only if the question asks for more than one)>",
                 images=images(r["image"]), gold=r["answer"], category=r["skill"]) for r in rows]


def mmmu(data_dir=None):
    import re
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    tags = lambda s: re.sub(r"<image (\d+)>", r"[image \1]", s)
    root = snapshot_download("MMMU/MMMU", repo_type="dataset", allow_patterns="*/validation-*.parquet")
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "validation-*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            images = []
            for k in range(1, 8):
                im = r.get(f"image_{k}")
                if im is not None:
                    buf = io.BytesIO()
                    Image.open(io.BytesIO(im["bytes"])).convert("RGB").save(buf, format="PNG")
                    images.append(base64.b64encode(buf.getvalue()).decode())
            opts = ast.literal_eval(r["options"]) if r["options"] else []
            mc = r["question_type"] == "multiple-choice" and len(opts) >= 2
            out.append(dict(id=r["id"], question=tags(r["question"]).strip(),
                            options="\n".join(f"{LETTERS[i]}. {tags(o)}" for i, o in enumerate(opts)) if mc else "",
                            letters=list(LETTERS[:len(opts)]) if mc else [], mc=mc,
                            fmt="<the letter of the correct option>" if mc else "<a number, word or short phrase>", images=images,
                            gold=r["answer"], category=os.path.basename(os.path.dirname(f))))
    return out


BENCHMARKS = {"mathvista": mathvista, "mathvision": mathvision, "mmmu": mmmu, "wemath": wemath, "logicvista": logicvista}


def load(name, data_dir):
    return BENCHMARKS[name](data_dir)


def prepare_images(images, max_pixels=MAX_PIXELS):
    """base64 images; an image above max_pixels is downscaled (bicubic) and re-encoded as PNG"""
    out = []
    for b in images:
        im = Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
        w, h = im.size
        if w * h <= max_pixels:
            out.append(b)
            continue
        s = math.sqrt(max_pixels / (w * h))
        im = im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out
