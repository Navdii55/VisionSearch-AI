from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from backend.utils.image_utils import bgr_to_rgb, load_image, rgb_to_bgr


class ImageTest(unittest.TestCase):
    def test_formats_and_color_conversion(self):
        with TemporaryDirectory() as directory:
            for extension, mode, pixel in (("png", "L", 120), ("webp", "RGBA", (20, 40, 60, 128)),
                                          ("jpg", "RGB", (20, 40, 60)), ("jpeg", "RGB", (20, 40, 60))):
                with self.subTest(extension=extension):
                    path = Path(directory) / f"image with spaces.{extension}"
                    Image.new(mode, (12, 10), pixel).save(path)
                    image = load_image(path, 1000)
                    self.assertEqual((image.mode, image.size), ("RGB", (12, 10)))
                    self.assertEqual(bgr_to_rgb(rgb_to_bgr(image)).tobytes(), image.tobytes())

    def test_exif_orientation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "portrait.jpg"
            source = Image.new("RGB", (30, 10))
            exif = source.getexif()
            exif[274] = 6
            source.save(path, exif=exif)
            self.assertEqual(load_image(path, 1000).size, (10, 30))

    def test_missing_corrupt_and_large_images(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            with self.assertRaisesRegex(ValueError, "does not exist"):
                load_image(path, 100)
            path.write_bytes(b"corrupt image")
            with self.assertRaisesRegex(ValueError, "Cannot decode"):
                load_image(path, 100)
            Image.new("RGB", (15, 15)).save(path)
            with self.assertRaisesRegex(ValueError, "225|pixel limit"):
                load_image(path, 100)
