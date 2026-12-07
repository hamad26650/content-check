"""Create clearly synthetic, non-personal demo screenshots and image fixtures."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parents[1] / "Screenshots" / "Input_Samples"


def font(size: int) -> ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def screenshot() -> None:
    image = Image.new("RGB", (960, 720), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 960, 86), fill="#0A0A0A")
    draw.text((32, 24), "SAMPLE CHAT  ·  SYNTHETIC FIXTURE", font=font(24), fill="#FFFFFF")
    draw.text((32, 105), "Today  ·  10:42 AM", font=font(17), fill="#6B6B6B")
    draw.rounded_rectangle((34, 153, 620, 286), radius=4, fill="#F3F3F3", outline="#D9D9D9", width=2)
    draw.text((58, 177), "Your delivery could not be completed.", font=font(22), fill="#0A0A0A")
    draw.text((58, 218), "Confirm your address to reschedule.", font=font(22), fill="#0A0A0A")
    draw.text((58, 253), "sample fixture · no real person", font=font(14), fill="#6B6B6B")
    draw.rounded_rectangle((280, 329, 920, 477), radius=4, fill="#E8420F")
    draw.text((307, 356), "Use this example link:", font=font(22), fill="#FFFFFF")
    draw.text((307, 400), "http://delivery-check.example.test/track", font=font(20), fill="#FFFFFF")
    draw.rectangle((0, 648, 960, 720), fill="#F3F3F3")
    draw.rectangle((24, 666, 815, 704), outline="#6B6B6B", width=2)
    draw.text((43, 672), "Synthetic message screenshot for local demo", font=font(16), fill="#6B6B6B")
    image.save(DEST / "synthetic-chat.png", optimize=True)


def product() -> None:
    image = Image.new("RGB", (768, 768), "#F3F3F3")
    draw = ImageDraw.Draw(image)
    draw.rectangle((82, 95, 686, 674), fill="#FFFFFF", outline="#0A0A0A", width=5)
    draw.rectangle((82, 95, 686, 194), fill="#E8420F")
    draw.text((120, 126), "SYNTHETIC PRODUCT STUDY", font=font(25), fill="#FFFFFF")
    draw.rectangle((204, 273, 565, 554), fill="#D9D9D9", outline="#0A0A0A", width=4)
    draw.rectangle((236, 307, 531, 492), fill="#FFFFFF", outline="#6B6B6B", width=2)
    draw.text((260, 342), "OBJECT", font=font(37), fill="#0A0A0A")
    draw.rectangle((260, 418, 499, 467), fill="#E8420F")
    draw.text((273, 428), "SAMPLE ONLY", font=font(19), fill="#FFFFFF")
    draw.text((120, 606), "Generated geometric demo artwork · not a real product", font=font(16), fill="#6B6B6B")
    image.save(DEST / "synthetic-product.png", optimize=True)


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    screenshot()
    product()
    print(f"Created 2 synthetic fixtures in {DEST}")


if __name__ == "__main__":
    main()
