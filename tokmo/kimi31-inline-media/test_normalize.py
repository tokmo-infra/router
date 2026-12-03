import base64
import copy
import io
import json
import struct
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from normalize import (
    VIDEO_BYTES,
    MediaPolicyError,
    inspect_video,
    normalize_chat,
    normalize_video,
)


def image_part(size, fmt, color, **save_options):
    buf = io.BytesIO()
    image = Image.new("RGBA", size, color)
    if fmt == "JPEG":
        image = image.convert("RGB")
    image.save(buf, format=fmt, **save_options)
    url = (
        f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
    )
    return {"type": "image_url", "image_url": {"url": url}}


class InlineMediaTests(unittest.TestCase):
    def test_small_history_and_tenant_salt_are_preserved(self):
        part = image_part((64, 32), "WEBP", (255, 14, 77, 190), lossless=True)
        original = {
            "messages": [
                {"role": "user", "content": [part]},
                {"role": "assistant", "content": "Seen."},
            ],
            "cache_salt": "tenant-test",
            "stream": True,
        }
        normalized, items = normalize_chat(original)
        self.assertEqual(normalized, original)
        self.assertFalse(items[0]["changed"])

    def test_large_file_preserves_bytes_alpha_uuid_and_part_order(self):
        part = image_part((1600, 1200), "PNG", (15, 70, 220, 183), compress_level=0)
        part["uuid"] = "original"
        question = {"type": "text", "text": "What color?"}
        body = {"messages": [{"role": "user", "content": [question, part, question]}]}
        result, items = normalize_chat(body)
        first, preserved, last = result["messages"][0]["content"]
        self.assertEqual(first, last)
        self.assertIs(preserved, part)
        self.assertEqual(result, body)
        self.assertIn("uuid", part)
        data = base64.b64decode(preserved["image_url"]["url"].split(",", 1)[1])
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(
                (image.size, image.getpixel((0, 0))), ((1600, 1200), (15, 70, 220, 183))
            )
        self.assertGreater(items[0]["input_bytes"], 4 * 1024**2)
        self.assertEqual(items[0]["output_bytes"], items[0]["input_bytes"])
        self.assertFalse(items[0]["changed"])

    def test_appending_screenshots_and_text_preserves_full_history(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            with self.subTest(format=fmt):
                part = image_part((1920, 1080), fmt, (20, 80, 160, 180))
                request = {"messages": [], "cache_salt": "tenant-test", "stream": True}
                previous = []
                for count in range(1, 10):
                    request["messages"].append({"role": "user", "content": [part]})
                    snapshot = copy.deepcopy(request)
                    result, items = normalize_chat(request)
                    self.assertEqual(request, snapshot)
                    self.assertEqual(result, request)
                    self.assertEqual(result["messages"][:-1], previous)
                    self.assertTrue(all(not item["changed"] for item in items))
                    if count >= 4:
                        self.assertGreater(
                            sum(item["visual_tokens"] for item in items), 8192
                        )
                    previous = result["messages"]
                request["messages"].append({"role": "user", "content": "Continue."})
                result, _ = normalize_chat(request)
                self.assertEqual(result["messages"][:-1], previous)
                self.assertEqual(normalize_chat(result)[0], result)

    def test_single_4k_image_uses_native_tokens_without_router_resize(self):
        part = image_part((4096, 2160), "PNG", "blue")
        request = {"messages": [{"role": "user", "content": [part]}]}
        result, items = normalize_chat(request)
        self.assertEqual(result, request)
        self.assertEqual(items[0]["visual_tokens"], 147 * 78)
        self.assertFalse(items[0]["changed"])

    def test_image_count_is_not_limited_by_a_shared_visual_budget(self):
        part = image_part((28, 28), "PNG", "blue")
        request = {"messages": [{"role": "user", "content": [part] * 129}]}
        result, items = normalize_chat(request)
        self.assertEqual(result, request)
        self.assertEqual(len(items), 129)

    def test_invalid_images_and_request_byte_limits_still_fail(self):
        part = image_part((64, 32), "PNG", "blue")
        request = {"messages": [{"role": "user", "content": [part]}]}
        with patch("normalize.MAX_INPUT_BYTES", 1):
            with self.assertRaisesRegex(MediaPolicyError, "input limit"):
                normalize_chat(request)
        with patch("normalize.MAX_SOURCE_PIXELS", 1):
            with self.assertRaisesRegex(MediaPolicyError, "pixel dimensions"):
                normalize_chat(request)
        wrong_mime = copy.deepcopy(request)
        wrong_mime["messages"][0]["content"][0]["image_url"]["url"] = part["image_url"][
            "url"
        ].replace("image/png", "image/jpeg")
        with self.assertRaisesRegex(MediaPolicyError, "Image format"):
            normalize_chat(wrong_mime)

    def test_video_has_fixed_duration_and_reproducible_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:s=224x224:r=8:d=2",
                    "-threads",
                    "1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(path),
                ],
                check=True,
            )
            raw = path.read_bytes()
        encoded, mime, tokens = normalize_video(raw, 32)
        self.assertEqual(mime, "video/mp4")
        self.assertLessEqual(tokens, 32)
        self.assertEqual(inspect_video(encoded)[2], 2)
        self.assertEqual(normalize_video(raw, 32)[0], encoded)

        # A valid MP4 free-space box isolates the file-size gate from geometry and tokens.
        self.assertEqual(VIDEO_BYTES, 100_000_000)
        box_size = 65536
        padded = raw + box_size.to_bytes(4, "big") + b"free" + bytes(box_size - 8)
        with patch("normalize.VIDEO_BYTES", len(padded)):
            self.assertIs(normalize_video(padded, 8192)[0], padded)
        with patch("normalize.VIDEO_BYTES", len(padded) - 1):
            smaller, _, _ = normalize_video(padded, 8192)
            self.assertLess(len(smaller), len(padded))
            self.assertEqual(inspect_video(smaller)[2], inspect_video(raw)[2])

    def test_images_do_not_change_video_budget_or_historical_video_bytes(self):
        video = {
            "type": "video_url",
            "uuid": "source-video",
            "video_url": {
                "url": "data:video/mp4;base64,"
                + base64.b64encode(b"video-source").decode()
            },
        }
        picture = image_part((1920, 1080), "PNG", "blue")
        with patch(
            "normalize.normalize_video", return_value=(b"reencoded", "video/mp4", 8192)
        ) as process:
            requests = [[video], [video] + [picture] * 8, [picture] * 8 + [video]]
            results = []
            for parts in requests:
                result, items = normalize_chat(
                    {"messages": [{"role": "user", "content": parts}]}
                )
                videos = [
                    item
                    for item in result["messages"][0]["content"]
                    if item["type"] == "video_url"
                ]
                results.append(videos[0])
                self.assertNotIn("uuid", videos[0])
                self.assertIn("uuid", video)
                self.assertEqual(sum(item["changed"] for item in items), 1)
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], results[2])
            self.assertTrue(
                all(
                    call.args == (b"video-source", 8192)
                    for call in process.call_args_list
                )
            )
        with self.assertRaisesRegex(MediaPolicyError, "At most one video"):
            with patch(
                "normalize.normalize_video",
                return_value=(b"video-source", "video/mp4", 1),
            ):
                normalize_chat(
                    {"messages": [{"role": "user", "content": [video, video]}]}
                )

    def test_router_worker_recovers_after_invalid_input_and_returns_only_replacements(
        self,
    ):
        small = image_part((64, 32), "PNG", "blue")
        large = image_part((1600, 1200), "PNG", (14, 97, 204, 185), compress_level=0)
        frames = [
            [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
            [small, large],
            [small, large] + [small] * 7,
        ]
        payload = io.BytesIO()
        for parts in frames:
            data = json.dumps(parts).encode()
            payload.write(struct.pack(">I", len(data)) + data)
        worker = Path(__file__).with_name("normalize.py")
        response = subprocess.run(
            [sys.executable, str(worker)],
            input=payload.getvalue(),
            capture_output=True,
            timeout=30,
            check=True,
        )
        stream = io.BytesIO(response.stdout)
        self.assertEqual(stream.readline(), b"K31\n")

        def read_frame():
            (size,) = struct.unpack(">I", stream.read(4))
            return json.loads(stream.read(size))

        self.assertIn("error", read_frame())
        reply = read_frame()
        self.assertEqual(reply["rewritten"], 0)
        self.assertEqual(reply["replacements"], [None, None])
        appended = read_frame()
        self.assertEqual(appended["rewritten"], 0)
        self.assertEqual(appended["replacements"], [None] * 9)
        self.assertEqual(stream.read(), b"")

    def test_endpoint_only_accepts_inline_media(self):
        with self.assertRaisesRegex(MediaPolicyError, "data URLs"):
            normalize_chat(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "https://example.invalid/p.png"
                                    },
                                }
                            ],
                        }
                    ]
                }
            )
