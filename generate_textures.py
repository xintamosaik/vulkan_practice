#!/usr/bin/env python3
"""Generate Minecraft-style block textures."""

from PIL import Image
import random
import os

TEXTURES_DIR = "textures"
os.makedirs(TEXTURES_DIR, exist_ok=True)


def clamp(v):
    return max(0, min(255, int(v)))


def generate_dirt(width=16, height=16):
    """Brown noise texture for dirt blocks."""
    img = Image.new('RGB', (width, height))
    pixels = img.load()
    for y in range(height):
        for x in range(width):
            base = random.randint(60, 120)
            r = clamp(base + random.randint(-20, 20))
            g = clamp(base // 2 + random.randint(-10, 10))
            b = clamp(base // 3 + random.randint(-10, 10))
            pixels[x, y] = (r, g, b)
    img.save(os.path.join(TEXTURES_DIR, "dirt.png"))
    print(f"Generated {TEXTURES_DIR}/dirt.png ({width}x{height})")


def generate_stone(width=16, height=16):
    """Soft gray noise texture for stone blocks."""
    img = Image.new('RGB', (width, height))
    pixels = img.load()
    for y in range(height):
        for x in range(width):
            base = random.randint(100, 160)
            v = clamp(base + random.randint(-15, 15))
            pixels[x, y] = (v, v, v)  # grayscale
    img.save(os.path.join(TEXTURES_DIR, "stone.png"))
    print(f"Generated {TEXTURES_DIR}/stone.png ({width}x{height})")


def generate_sand(width=16, height=16):
    """Soft yellow noise texture for sand blocks."""
    img = Image.new('RGB', (width, height))
    pixels = img.load()
    for y in range(height):
        for x in range(width):
            base = random.randint(200, 240)
            r = clamp(base + random.randint(-10, 10))
            g = clamp(base - 10 + random.randint(-10, 10))
            b = clamp(base - 40 + random.randint(-10, 10))
            pixels[x, y] = (r, g, b)
    img.save(os.path.join(TEXTURES_DIR, "sand.png"))
    print(f"Generated {TEXTURES_DIR}/sand.png ({width}x{height})")


if __name__ == "__main__":
    generate_dirt()
    generate_stone()
    generate_sand()
