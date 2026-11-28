import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INPUT_FILES = [
    "case_a_golf_dense_swing.png",
    "case_b_baseball_clip_misalignment.png",
    "case_c_snatch_phase_coverage.png",
]


SUBFIG_LABELS = [
    "(a) golf_driving",
    "(b) hitting_baseball",
    "(c) snatch_weight_lifting",
]


def get_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]

    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)

    return ImageFont.load_default()


def resize_to_width(image, target_width):
    if image.width == target_width:
        return image

    new_height = int(image.height * target_width / image.width)
    return image.resize((target_width, new_height), Image.Resampling.LANCZOS)


def trim_row_vertical(image, threshold=245, pad_top=2, pad_bottom=8):
    """仅裁掉行图上下多余白边，保留 t=xx。"""
    arr = np.array(image.convert("RGB"))
    non_white = np.any(arr < threshold, axis=2)

    row_count = non_white.sum(axis=1)
    active_rows = np.where(row_count > 5)[0]

    if len(active_rows) == 0:
        return image

    top = max(0, int(active_rows[0]) - pad_top)
    bottom = min(image.height, int(active_rows[-1]) + pad_bottom)

    return image.crop((0, top, image.width, bottom))


def crop_two_rows_from_case(image):
    """
    从原始 case 图裁出两行：
    SlowFast 行、Ours 行。
    """
    image = image.convert("RGB")
    width, height = image.size

    slowfast_row = image.crop((
        0,
        int(height * 0.093),
        width,
        int(height * 0.355)
    ))

    ours_row = image.crop((
        0,
        int(height * 0.348),
        width,
        int(height * 0.660)
    ))

    slowfast_row = trim_row_vertical(
        slowfast_row,
        pad_top=2,
        pad_bottom=4
    )

    ours_row = trim_row_vertical(
        ours_row,
        pad_top=2,
        pad_bottom=10
    )

    return slowfast_row, ours_row


def find_frame_bands(row_image, expected_tiles=8):
    """
    仅根据每张帧图的上半区域定位横向位置。
    不检测底部 t=xx，避免 t=xx 被识别成额外 tile。
    """
    arr = np.array(row_image.convert("RGB"))
    h, w = arr.shape[:2]

    # 只使用上方帧图区域，排除下方 t=xx 文字
    detect_h = int(h * 0.72)
    start_x = int(w * 0.095)

    roi = arr[:detect_h, start_x:, :]
    non_white = np.any(roi < 245, axis=2)

    col_count = non_white.sum(axis=0)
    min_pixels = max(5, int(detect_h * 0.03))
    active = col_count > min_pixels

    bands = []
    in_band = False
    band_start = 0

    for i, flag in enumerate(active):
        if flag and not in_band:
            in_band = True
            band_start = i
        elif not flag and in_band:
            band_end = i - 1

            if band_end - band_start + 1 >= int(w * 0.025):
                bands.append((
                    start_x + band_start,
                    start_x + band_end
                ))

            in_band = False

    if in_band:
        band_end = len(active) - 1
        if band_end - band_start + 1 >= int(w * 0.025):
            bands.append((
                start_x + band_start,
                start_x + band_end
            ))

    # 正常情况下应该刚好是 8 个图片区域
    if len(bands) == expected_tiles:
        return bands

    # 检测不稳定时使用 8 等分兜底方案
    active_cols = np.where(active)[0]

    if len(active_cols) == 0:
        raise RuntimeError("Cannot locate frame regions in this row.")

    left = start_x + int(active_cols[0])
    right = start_x + int(active_cols[-1])

    span = right - left + 1
    cell_width = span / expected_tiles

    fallback_bands = []
    for i in range(expected_tiles):
        x0 = int(round(left + i * cell_width))
        x1 = int(round(left + (i + 1) * cell_width)) - 1
        fallback_bands.append((x0, x1))

    print(
        f"Warning: detected {len(bands)} frame regions; "
        "using equal-width fallback segmentation."
    )

    return fallback_bands


def crop_tile_horizontally(tile, pad=1):
    """
    利用 tile 上方的图片部分确定左右边界，
    再连同 t=xx 一起裁出。
    """
    arr = np.array(tile.convert("RGB"))
    h, w = arr.shape[:2]

    detect_h = int(h * 0.72)
    non_white = np.any(arr[:detect_h] < 245, axis=2)

    col_count = non_white.sum(axis=0)
    active_cols = np.where(col_count > max(4, int(detect_h * 0.03)))[0]

    if len(active_cols) == 0:
        return tile

    left = max(0, int(active_cols[0]) - pad)
    right = min(w, int(active_cols[-1]) + pad + 1)

    return tile.crop((left, 0, right, h))


def split_row_into_tiles(row_image, expected_tiles=8):
    """将单行图拆成 8 个“帧图 + t=xx”小块。"""
    bands = find_frame_bands(row_image, expected_tiles=expected_tiles)

    tiles = []

    for x0, x1 in bands:
        x0 = max(0, x0 - 2)
        x1 = min(row_image.width - 1, x1 + 2)

        tile = row_image.crop((x0, 0, x1 + 1, row_image.height))
        tile = crop_tile_horizontally(tile, pad=1)

        tiles.append(tile)

    return tiles


def make_compact_row(
    row_image,
    row_label,
    tile_gap=1,
    label_width_ratio=0.070
):
    """
    将同一行的 8 张图重新紧密排列。
    tile_gap=1 表示相邻两张图仅保留 1 像素空隙。
    """
    tiles = split_row_into_tiles(row_image, expected_tiles=8)

    max_tile_width = max(tile.width for tile in tiles)
    max_tile_height = max(tile.height for tile in tiles)

    normalized_tiles = []

    for tile in tiles:
        tile_canvas = Image.new(
            "RGB",
            (max_tile_width, max_tile_height),
            "white"
        )

        x = (max_tile_width - tile.width) // 2
        tile_canvas.paste(tile, (x, 0))

        normalized_tiles.append(tile_canvas)

    label_width = int(row_image.width * label_width_ratio)

    total_width = (
        label_width
        + len(normalized_tiles) * max_tile_width
        + (len(normalized_tiles) - 1) * tile_gap
    )

    row_canvas = Image.new(
        "RGB",
        (total_width, max_tile_height),
        "white"
    )

    draw = ImageDraw.Draw(row_canvas)

    font_size = max(15, int(row_image.width * 0.011))
    font = get_font(font_size)

    draw.text(
        (label_width // 2, max_tile_height // 2),
        row_label,
        font=font,
        fill="black",
        anchor="mm"
    )

    current_x = label_width

    for tile in normalized_tiles:
        row_canvas.paste(tile, (current_x, 0))
        current_x += max_tile_width + tile_gap

    return row_canvas


def build_panel(image):
    slowfast_row, ours_row = crop_two_rows_from_case(image)

    slowfast_compact = make_compact_row(
        slowfast_row,
        row_label="SlowFast",
        tile_gap=1
    )

    ours_compact = make_compact_row(
        ours_row,
        row_label="Ours",
        tile_gap=1
    )

    target_width = max(slowfast_compact.width, ours_compact.width)

    def expand_width(img):
        if img.width == target_width:
            return img

        canvas = Image.new(
            "RGB",
            (target_width, img.height),
            "white"
        )

        canvas.paste(img, (0, 0))
        return canvas

    slowfast_compact = expand_width(slowfast_compact)
    ours_compact = expand_width(ours_compact)

    # SlowFast 与 Ours 两行间只保留 1px
    row_gap = 1

    panel_height = (
        slowfast_compact.height
        + row_gap
        + ours_compact.height
    )

    panel = Image.new(
        "RGB",
        (target_width, panel_height),
        "white"
    )

    panel.paste(slowfast_compact, (0, 0))
    panel.paste(
        ours_compact,
        (0, slowfast_compact.height + row_gap)
    )

    return panel


def build_figure(input_dir):
    panels = []

    for filename in INPUT_FILES:
        image_path = input_dir / filename

        if not image_path.exists():
            raise FileNotFoundError(f"Cannot find: {image_path}")

        image = Image.open(image_path)
        panel = build_panel(image)

        panels.append(panel)
        print(f"Loaded: {image_path.name}")

    target_width = min(panel.width for panel in panels)
    panels = [resize_to_width(panel, target_width) for panel in panels]

    side_margin = max(12, int(target_width * 0.006))
    category_gap = max(8, int(target_width * 0.004))
    caption_height = max(18, int(target_width * 0.010))

    canvas_width = target_width + 2 * side_margin

    canvas_height = (
        side_margin
        + sum(panel.height for panel in panels)
        + len(panels) * caption_height
        + (len(panels) - 1) * category_gap
        + side_margin
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)
    subfig_font = get_font(max(12, int(target_width * 0.009)))

    current_y = side_margin

    for index, (panel, label) in enumerate(
        zip(panels, SUBFIG_LABELS)
    ):
        canvas.paste(panel, (side_margin, current_y))

        label_y = current_y + panel.height + caption_height // 2

        draw.text(
            (canvas_width // 2, label_y),
            label,
            font=subfig_font,
            fill="black",
            anchor="mm"
        )

        current_y += panel.height + caption_height

        if index != len(panels) - 1:
            current_y += category_gap

    return canvas


def save_outputs(canvas, output_prefix):
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")

    canvas.save(png_path, dpi=(300, 300))
    canvas.save(pdf_path, "PDF", resolution=300.0)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-prefix", type=str, required=True)

    args = parser.parse_args()

    canvas = build_figure(Path(args.input_dir))
    save_outputs(canvas, args.output_prefix)


if __name__ == "__main__":
    main()