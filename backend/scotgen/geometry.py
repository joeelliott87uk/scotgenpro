"""
What a picture's size MEANS, in one place: the pixels, the latent grid, the token grid, and which view of a photograph
it corresponds to. The studio, the Sketchbook's card and the Training Diary all read it from here.

"4K" used to mean different things in different files. The card's own sum did not know the label at all and quietly
drew a 1K picture instead; and the view it told the model it was drawing was worked out from the token count, with
no case for the native view. A label is now resolved once into actual numbers, those numbers travel with the job,
and a size nobody has defined is refused in words, never swapped for a smaller one.

Three different things, which are not interchangeable:
  - pixels      the picture's width and height;
  - latent grid the codec's grid: one cell for every `codec_stride` pixels each way;
  - token grid  the model's grid: one token for every `token_pixels` pixels each way.
And the VIEW SCALE: how far the picture sits from a photograph's full size, as the model was taught it. 1 is the
native view (the photograph itself, up to 4,096 on its long edge), 2 is half size, 4 is quarter size. It is a
position signal for the model. It has nothing to do with guidance strength or with how latents are normalised.

Usage:
    python -m scotgen.geometry --self-test
"""

CONTRACT = 1                        # the version of these definitions; a job says which it was resolved under

# 1K and 2K keep the meaning they have always had here: an area (about one megapixel, and four), whatever the shape.
# 4K is the native view: 4,096 pixels on the long edge, the largest frame a photograph is ever prepared at.
SIZES = {
    "1K": {"area": 1024 * 1024, "view_scale": 4.0},
    "2K": {"area": 2048 * 2048, "view_scale": 2.0},
    "4K": {"long_edge": 4096, "view_scale": 1.0},
}
ASPECTS = ("2:3", "3:2", "1:1", "4:5", "16:9", "9:16", "4:3", "3:4")


class Unsupported(ValueError):
    """A size or shape nobody has defined. Said in words; never swapped for something else."""


def resolve(aspect, size, token_pixels=32, codec_stride=16):
    """
    A shape ("16:9") and a size label ("1K", "2K", "4K") as actual geometry:
    {"contract", "size", "aspect", "width", "height", "latent": [rows, columns], "tokens": [rows, columns], "view_scale"}.
    `token_pixels` and `codec_stride` come from the model and codec actually in use, not from an assumption.
    Both sides are whole tokens. Raises Unsupported for a label or shape that is not defined.
    """
    if size not in SIZES:
        raise Unsupported(f"There is no picture size called {size}. The sizes are {', '.join(SIZES)}.")
    try:
        across, down = (float(part) for part in str(aspect).split(":"))
        assert across > 0 and down > 0
    except (ValueError, AssertionError):
        raise Unsupported(f"{aspect} is not a shape. Give it as width:height, such as 16:9.") from None
    if token_pixels % codec_stride:
        raise Unsupported(f"A token of {token_pixels} pixels is not a whole number of the codec's {codec_stride}-pixel cells.")
    rule = SIZES[size]
    if "area" in rule:
        width = (rule["area"] * across / down) ** 0.5
        height = width * down / across
    else:
        width, height = (rule["long_edge"], rule["long_edge"] * down / across) if across >= down \
            else (rule["long_edge"] * across / down, rule["long_edge"])
    width = max(8 * token_pixels, int(round(width / token_pixels)) * token_pixels)
    height = max(8 * token_pixels, int(round(height / token_pixels)) * token_pixels)
    return {"contract": CONTRACT, "size": size, "aspect": aspect, "width": width, "height": height,
            "latent": [height // codec_stride, width // codec_stride],
            "tokens": [height // token_pixels, width // token_pixels], "view_scale": rule["view_scale"]}


def checked(geometry, token_pixels=32, codec_stride=16):
    """
    Geometry that came with a job, checked by whoever is about to draw it against the model it actually holds.
    Returns (rows, columns, view_scale, width, height). Raises Unsupported if it was resolved under definitions this
    code does not know, or does not fit this model's tokens: a picture is never drawn at "something near".
    """
    if not isinstance(geometry, dict) or geometry.get("contract") != CONTRACT:
        raise Unsupported(f"This picture's size was worked out under definitions ({(geometry or {}).get('contract')}) this card does not know.")
    width, height = int(geometry["width"]), int(geometry["height"])
    if width % token_pixels or height % token_pixels:
        raise Unsupported(f"{width} by {height} is not a whole number of this model's {token_pixels}-pixel tokens.")
    rows, columns = height // token_pixels, width // token_pixels
    if [rows, columns] != list(geometry.get("tokens") or []) or [height // codec_stride, width // codec_stride] != list(geometry.get("latent") or []):
        raise Unsupported("The grids that came with this picture do not match its pixels for this model.")
    return rows, columns, float(geometry["view_scale"]), width, height


def self_test():
    # 1K and 2K mean exactly what they always have here.
    assert (resolve("1:1", "1K")["width"], resolve("1:1", "1K")["height"]) == (1024, 1024)
    assert (resolve("16:9", "1K")["width"], resolve("16:9", "1K")["height"]) == (1376, 768)
    assert (resolve("1:1", "2K")["width"], resolve("1:1", "2K")["height"]) == (2048, 2048)
    assert resolve("1:1", "1K")["view_scale"] == 4.0 and resolve("3:2", "2K")["view_scale"] == 2.0
    # 4K is the native view: 4,096 on the long edge, whole tokens, and the model is told it is the native view.
    for aspect, pixels in (("1:1", (4096, 4096)), ("4:3", (4096, 3072)), ("3:4", (3072, 4096)), ("16:9", (4096, 2304)), ("9:16", (2304, 4096))):
        made = resolve(aspect, "4K")
        assert (made["width"], made["height"]) == pixels and made["view_scale"] == 1.0, (aspect, made)
        assert made["tokens"] == [pixels[1] // 32, pixels[0] // 32] and made["latent"] == [pixels[1] // 16, pixels[0] // 16]
    # Pixels, latent cells and tokens are three different counts, each from the real codec and model.
    wide = resolve("16:9", "4K", token_pixels=32, codec_stride=16)
    assert wide["latent"] == [144, 256] and wide["tokens"] == [72, 128]
    assert resolve("1:1", "1K", token_pixels=16, codec_stride=16)["tokens"] == [64, 64]
    # A size or shape nobody defined is refused in words. It is not drawn as something smaller.
    for bad in (("1:1", "8K"), ("wide", "1K"), ("0:1", "1K")):
        try:
            resolve(*bad)
            raise AssertionError(bad)
        except Unsupported:
            pass
    # Whoever draws it checks what came with the job against the model it holds.
    assert checked(wide) == (72, 128, 1.0, 4096, 2304)
    for broken in ({**wide, "contract": 99}, {**wide, "width": 4100}, {**wide, "tokens": [10, 10]}, None):
        try:
            checked(broken)
            raise AssertionError(broken)
        except Unsupported:
            pass
    print("GEOMETRY SELF-TEST PASSED")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
