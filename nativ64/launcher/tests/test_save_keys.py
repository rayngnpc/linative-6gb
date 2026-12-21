"""Save keys: the key file, the white-box cipher, the header hash, opening saves, the guide and where
keys never go.

Every key, IV, save and executable here is generated in code; no game data is used."""

import io
import os
import random
import struct
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import TempHome  # noqa: E402

from PySide6 import QtWidgets  # noqa: E402

from nativ64_launcher import save_crypto as crypto, save_keys as sk, save_payload as sp, saves, ziplogs  # noqa: E402
from nativ64_launcher import save_keys_wizard as kw  # noqa: E402
from nativ64_launcher import save_list as sv  # noqa: E402
import test_save_viewer as tv  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

STAMP = (0x5F00_1234, 0x0A00_0000)
CONFIG = tv.CONFIG
IV = bytes(random.Random(8).randrange(256) for _ in range(16))


# A synthetic white box: random bijections and words, never the game's ------------------------

def _perm(rnd) -> bytes:
    p = list(range(256))
    rnd.shuffle(p)
    return bytes(p)


def static_raw(seed: int) -> bytes:
    """One direction's static tables: 16 byte bijections, then 16 tables of 256 words."""
    rnd = random.Random(seed)
    return (b"".join(_perm(rnd) for _ in range(16))
            + b"".join(struct.pack("<256I", *[rnd.getrandbits(32) for _ in range(256)]) for _ in range(16)))


def key_object(direction: int, seed: int) -> bytes:
    rnd = random.Random(seed)
    return (struct.pack("<I", crypto.OBJECT_MAGIC[direction])
            + bytes(rnd.getrandbits(8) for _ in range(4 * crypto.WORDS))
            + b"".join(_perm(rnd) for _ in range(16)))


# Both directions use the same synthetic static tables and words, so they agree, as the game's must.
STATIC = static_raw(21)
LOAD_OBJ = key_object(1, 22)
SAVE_OBJ = struct.pack("<I", crypto.OBJECT_MAGIC[0]) + LOAD_OBJ[4:]
KEY = LOAD_OBJ  # what a capture usually holds first
OTHER = key_object(1, 99)  # a well-formed object of another key


def reference_block(static: bytes, obj: bytes, x: bytes) -> bytes:
    """The block function written from its rule (save_crypto's module text), not from its code."""
    inp = [static[256 * i:256 * (i + 1)] for i in range(16)]
    T = [struct.unpack_from("<256I", static, 4096 + 1024 * k) for k in range(16)]
    W = struct.unpack_from("<60I", obj, 4)
    out = [obj[244 + 256 * i:244 + 256 * (i + 1)] for i in range(16)]
    byte = lambda w, i: (w >> (24 - 8 * i)) & 255
    s = [sum(inp[4 * j + i][x[4 * j + i]] << (24 - 8 * i) for i in range(4)) ^ W[j] for j in range(4)]
    for r in range(13):
        n = []
        for j in range(4):
            v = W[4 + 4 * r + j]
            for i in range(4):
                src = (j + i) % 4
                v ^= T[4 * src + i][byte(s[src], i)]
            n.append(v)
        s = n
    return bytes(out[4 * j + i][byte(s[(j + i) % 4], i)] for j in range(4) for i in range(4))


def reference_ctr(data: bytes, obj=KEY, iv=IV, static=STATIC) -> bytes:
    c = int.from_bytes(iv, "big")
    out = bytearray()
    for n in range(0, len(data), 16):
        ks = reference_block(static, obj, ((c + n // 16) % (1 << 128)).to_bytes(16, "big"))
        out += bytes(a ^ b for a, b in zip(data[n:n + 16], ks))
    return bytes(out)


def key_file(keys: dict[int, bytes], stamp=STAMP) -> bytes:
    """The runner's layout (hooks/save_keys.rs `encode`)."""
    out = sk.MAGIC + struct.pack("<III", *stamp, len(keys))
    for d, k in keys.items():
        out += struct.pack("<BBHI", d, sk.ALGORITHM, sk.KEY_ID, len(k)) + k
    return out


def write_key_file(path: Path, data: bytes, mode=0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, mode)


CODE_VA, TABLES_VA, IV_VA = 0x5645000, 0x60C0000, 0x62FD000


def fake_exe(path: Path, iv=IV, stamp=STAMP, static=(STATIC, STATIC), code_ok=True) -> Path:
    """A minimal PE with three sections at this build's addresses: the block functions' code
    (only the references to their tables), the static tables of both directions, and the IV."""
    pe = 0x80
    head = bytearray(0x400)
    head[0:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, pe)
    head[pe:pe + 4] = b"PE\0\0"
    struct.pack_into("<H", head, pe + 6, 3)
    struct.pack_into("<I", head, pe + 8, stamp[0])
    struct.pack_into("<H", head, pe + 20, 0xF0)
    struct.pack_into("<I", head, pe + 24 + 0x38, stamp[1])
    code = bytearray(0x2000)
    for d in (0, 1):
        at = crypto.CODE_RVA[d] - CODE_VA
        base = crypto.STATIC_RVA[d] if code_ok else crypto.STATIC_RVA[d] + 4
        code[at + 0x10:at + 0x14] = struct.pack("<I", base)
        code[at + 0x150:at + 0x154] = struct.pack("<I", base + crypto.IN_LEN)
    tables = bytearray(0xB000)
    for d in (0, 1):
        at = crypto.STATIC_RVA[d] - TABLES_VA
        tables[at:at + crypto.STATIC_LEN] = static[d]
    ivsec = bytearray(0x1000)
    ivsec[crypto.IV_RVA - IV_VA:crypto.IV_RVA - IV_VA + 16] = iv
    sec = pe + 24 + 0xF0
    off = 0x400
    for n, (va, body) in enumerate(((CODE_VA, code), (TABLES_VA, tables), (IV_VA, ivsec))):
        struct.pack_into("<IIII", head, sec + 40 * n + 8, len(body), va, len(body), off)
        off += len(body)
    path.write_bytes(bytes(head) + bytes(code) + bytes(tables) + bytes(ivsec))
    return path


def cipher(iv=IV, static=(STATIC, STATIC)) -> crypto.ExeCipher:
    return crypto.ExeCipher(iv, STAMP, {0: crypto.Static(static[0]), 1: crypto.Static(static[1])})


def data_blob(plain: bytes, obj=KEY, iv=IV, kind=1, seed=1) -> bytearray:
    """A made-up encrypted data blob: header, a body encrypted by the reference cipher, a random tag."""
    rnd = random.Random(seed)
    d = bytearray(rnd.randrange(256) for _ in range(sk.HEADER_LEN))
    struct.pack_into("<I", d, 8, kind)
    struct.pack_into("<I", d, sk.PLAIN_END_AT, sk.HEADER_LEN + len(plain))
    sk.fix_header_hash(d)
    return d + reference_ctr(sk.pkcs7_pad(plain), obj, iv) + bytes(rnd.randrange(256) for _ in range(32))


def slot_file(name: bytes, plain: bytes, obj=KEY, iv=IV) -> bytes:
    """A gameplay save the viewer recognises, with an encrypted body."""
    length = sk.HEADER_LEN + len(sk.pkcs7_pad(plain)) + sk.TAG_LEN
    d, h = tv.asav_pair(name, "slot", length=length)
    d, h = bytearray(d), bytearray(h)
    struct.pack_into("<I", d, sk.PLAIN_END_AT, sk.HEADER_LEN + len(plain))
    h[28:36] = d[24:32]
    d[sk.HEADER_LEN:] = reference_ctr(sk.pkcs7_pad(plain), obj, iv) + bytes(32)
    sk.fix_header_hash(d)
    return tv.container(name, [(sp.DATA, bytes(d)), (sp.HEADER, bytes(h))])


class WhiteBox(unittest.TestCase):
    def test_block_matches_the_reference(self):
        box = cipher().box(1, KEY)
        rnd = random.Random(4)
        for _ in range(40):
            x = bytes(rnd.getrandbits(8) for _ in range(16))
            self.assertEqual(box.block(x), reference_block(STATIC, KEY, x))

    def test_counter_mode_matches_the_reference_and_wraps(self):
        data = bytes(random.Random(6).randrange(256) for _ in range(16 * 9 + 5))
        for iv in (IV, b"\xff" * 16, b"\x00" * 15 + b"\xfe"):
            c = cipher(iv)
            self.assertEqual(crypto.ctr(c, 1, KEY, data), reference_ctr(data, iv=iv))
            self.assertEqual(crypto.ctr(c, 1, KEY, crypto.ctr(c, 1, KEY, data)), data)

    def test_keystream_is_cached_and_extended(self):
        c = cipher()
        short = c.keystream(1, KEY, 40)
        long = c.keystream(1, KEY, 400)
        self.assertEqual(long[:40], short)
        self.assertEqual(long, reference_ctr(bytes(400)))
        c.forget()
        self.assertEqual(c.keystream(1, KEY, 400), long)

    def test_directions_agree_check(self):
        self.assertTrue(crypto.directions_agree(cipher(), {0: SAVE_OBJ, 1: LOAD_OBJ}))
        self.assertIsNone(crypto.directions_agree(cipher(), {1: LOAD_OBJ}))
        other_save = struct.pack("<I", crypto.OBJECT_MAGIC[0]) + OTHER[4:]
        self.assertFalse(crypto.directions_agree(cipher(), {0: other_save, 1: LOAD_OBJ}))

    def test_object_checks(self):
        self.assertIsNone(crypto.object_problem(1, LOAD_OBJ))
        self.assertIsNone(crypto.object_problem(0, SAVE_OBJ))
        self.assertIn("4340", crypto.object_problem(1, bytes(32)))
        self.assertIn("load direction's key object under save", crypto.object_problem(0, LOAD_OBJ))
        self.assertIn("unknown magic", crypto.object_problem(1, bytes(4340)))
        with self.assertRaises(crypto.CipherError):
            cipher().box(0, LOAD_OBJ)

    def test_padding(self):
        for n in range(0, 40):
            data = bytes(n)
            self.assertEqual(sk.pkcs7_unpad(sk.pkcs7_pad(data)), data)
        self.assertIsNone(sk.pkcs7_unpad(bytes(16)))
        self.assertIsNone(sk.pkcs7_unpad(bytes(15) + b"\x02"))
        self.assertIsNone(sk.pkcs7_unpad(bytes(15) + b"\x11"))
        self.assertIsNone(sk.pkcs7_unpad(bytes(14) + b"\x01\x02"))
        self.assertIsNone(sk.pkcs7_unpad(b""))
        self.assertIsNone(sk.pkcs7_unpad(bytes(17)))
        self.assertEqual(sk.pkcs7_unpad(b"\x10" * 16), b"")

    def test_nothing_shows_key_bytes(self):
        c = cipher()
        box = c.box(1, KEY)
        keys = sk.KeyFile(STAMP, {1: KEY})
        for text in (repr(c), repr(box), repr(c.static[1]), repr(keys), str(keys)):
            self.assertNotIn(KEY[4:20].hex(), text)
            self.assertNotIn(STATIC[:16].hex(), text)
            self.assertLess(len(text), 120)


class Executable(TempHome):
    def test_reads_the_tables_and_iv_by_address(self):
        other = static_raw(77)
        exe = fake_exe(self.root / "game.exe", static=(other, STATIC))
        c = sk.exe_cipher(exe)
        self.assertEqual((c.iv, c.stamp), (IV, STAMP))
        x = bytes(range(16))
        self.assertEqual(c.box(1, KEY).block(x), reference_block(STATIC, KEY, x))
        self.assertEqual(c.box(0, SAVE_OBJ).block(x), reference_block(other, SAVE_OBJ, x))

    def test_section_mapping(self):
        secs = [(0x1000, 0x500, 0x400, 0x600), (0x3000, 0x2000, 0xA00, 0x1000)]
        self.assertEqual(crypto.rva_offset(secs, 0x1010, 16), 0x410)
        self.assertEqual(crypto.rva_offset(secs, 0x3FF0, 16), 0xA00 + 0xFF0)
        self.assertIsNone(crypto.rva_offset(secs, 0x3FF8, 16))  # past the section's file data
        self.assertIsNone(crypto.rva_offset(secs, 0x2000, 4))  # between sections

    def test_refusals(self):
        (self.root / "bad.exe").write_bytes(b"MZ" + bytes(100))
        with self.assertRaises(ValueError):
            sk.exe_cipher(self.root / "bad.exe")
        with self.assertRaisesRegex(ValueError, "not the one this build has"):
            sk.exe_cipher(fake_exe(self.root / "other.exe", code_ok=False))


class KeyFile(TempHome):
    def test_the_runners_layout(self):
        # The layout of hooks/save_keys.rs encoding_is_the_documented_layout, with key objects.
        data = (b"N64SKEY1" + struct.pack("<III", 0x11223344, 0x55, 2)
                + bytes([1, 0x14, 0xC3, 0]) + struct.pack("<I", len(LOAD_OBJ)) + LOAD_OBJ
                + bytes([0, 0x14, 0xC3, 0]) + struct.pack("<I", len(SAVE_OBJ)) + SAVE_OBJ)
        f = sk.parse(data)
        self.assertEqual(f.stamp, (0x11223344, 0x55))
        self.assertEqual(f.keys, {1: LOAD_OBJ, 0: SAVE_OBJ})
        self.assertEqual([d for d, _ in f.objects()], [1, 0])

    def test_refusals(self):
        good = key_file({1: KEY})
        for bad in (b"", b"N64SKEY0" + good[8:], good + b"x", good[:-1],
                    key_file({1: KEY}).replace(bytes([0x14, 0xC3]), bytes([0x15, 0xC3])),
                    sk.MAGIC + struct.pack("<III", 1, 1, 0),
                    sk.MAGIC + struct.pack("<III", 1, 1, 2) + good[20:] + good[20:]):
            with self.assertRaises(sk.KeyFileError):
                sk.parse(bad)

    def test_only_the_games_key_objects(self):
        with self.assertRaisesRegex(sk.KeyFileError, "not the game's key object"):
            sk.parse(key_file({1: bytes(32)}))
        with self.assertRaisesRegex(sk.KeyFileError, "not the game's key object"):
            sk.parse(key_file({1: bytes(240)}))
        # The object's magic decides its direction, whatever the capture labelled it.
        kf = sk.parse(key_file({1: SAVE_OBJ}))
        self.assertEqual(set(kf.keys), {0})
        self.assertEqual(kf.relabelled, 1)
        with self.assertRaisesRegex(sk.KeyFileError, "repeats a key"):
            sk.parse(key_file({0: SAVE_OBJ}) [:20 - 4] + struct.pack("<I", 2) +
                     key_file({0: SAVE_OBJ})[20:] + key_file({1: SAVE_OBJ})[20:])

    def test_failed_capture_kept_with_its_reason(self):
        p = self.root / "k" / "game.keys.new"
        write_key_file(p, key_file({1: KEY}))
        kept = sk.keep_failed(p, "The key file holds save and load key objects that disagree.")
        self.assertEqual(kept, p.with_name("game.keys.failed"))
        self.assertFalse(p.exists())
        self.assertEqual(kept.stat().st_mode & 0o777, 0o600)
        note = kept.with_name("game.keys.failed.txt")
        self.assertEqual(note.stat().st_mode & 0o777, 0o600)
        self.assertIn("disagree", note.read_text())
        self.assertIsNone(sk.keep_failed(p, "gone"))

    def test_load_needs_a_private_regular_file(self):
        p = self.root / "k" / "game.keys"
        write_key_file(p, key_file({1: KEY}))
        self.assertEqual(sk.load(p).keys[1], KEY)
        os.chmod(p, 0o644)
        with self.assertRaisesRegex(sk.KeyFileError, "other users"):
            sk.load(p)
        os.chmod(p, 0o600)
        link = p.with_name("link.keys")
        link.symlink_to(p)
        with self.assertRaises(sk.KeyFileError):
            sk.load(link)
        with self.assertRaises(FileNotFoundError):
            sk.load(p.with_name("missing.keys"))

    def test_usable(self):
        self.assertIsNone(sk.usable(sk.KeyFile(STAMP, {0: SAVE_OBJ, 1: LOAD_OBJ}), cipher()))
        self.assertIn("another version", sk.usable(sk.KeyFile((1, 2), {1: KEY}), cipher()))
        other_save = struct.pack("<I", crypto.OBJECT_MAGIC[0]) + OTHER[4:]
        self.assertIn("disagree", sk.usable(sk.KeyFile(STAMP, {0: other_save, 1: LOAD_OBJ}), cipher()))


class Body(unittest.TestCase):
    PLAIN = bytes(random.Random(5).randrange(256) for _ in range(5000))
    KEYS = sk.KeyFile(STAMP, {1: KEY})

    def test_header_hash_matches_an_independent_one(self):
        def joaat(buf, seed):
            h = seed
            for c in buf:
                c = c - 256 if c >= 128 else c
                h = (h + c) & 0xFFFFFFFF
                h = (h + (h << 10)) & 0xFFFFFFFF
                h ^= h >> 6
            h = (h + (h << 3)) & 0xFFFFFFFF
            h ^= h >> 11
            return (h + (h << 15)) & 0xFFFFFFFF
        d = bytearray(random.Random(9).randrange(256) for _ in range(368))
        zeroed = bytearray(d)
        zeroed[352:356] = bytes(4)
        self.assertEqual(sk.header_hash(bytes(d)), joaat(bytes(zeroed), 0x4BF672ED))
        sk.fix_header_hash(d)
        self.assertTrue(sk.header_hash_ok(bytes(d)))

    def test_opens_with_the_right_key_only(self):
        d = bytes(data_blob(self.PLAIN))
        opened = sk.open_body(d, self.KEYS, cipher())
        self.assertIsInstance(opened, sk.Opened)
        self.assertEqual((opened.plaintext, opened.direction), (self.PLAIN, 1))
        # The save direction's object opens it too: counter mode runs the same block either way.
        self.assertEqual(sk.open_body(d, sk.KeyFile(STAMP, {0: SAVE_OBJ}), cipher()).direction, 0)
        self.assertEqual(sk.open_body(d, sk.KeyFile(STAMP, {1: OTHER}), cipher()),
                         "The captured key does not open this save")
        # Another IV changes every block in counter mode.
        self.assertEqual(sk.open_body(d, self.KEYS, cipher(iv=bytes(16))), "The captured key does not open this save")

    def test_refusals(self):
        d = data_blob(self.PLAIN)
        c = cipher()
        bad = bytearray(d)
        bad[100] ^= 1
        self.assertEqual(sk.open_body(bytes(bad), self.KEYS, c), "Header hash does not match")
        self.assertEqual(sk.open_body(bytes(d[:-1]), self.KEYS, c), "Encrypted part is not whole blocks")
        self.assertEqual(sk.open_body(bytes(data_blob(self.PLAIN, kind=2)), self.KEYS, c), "Not an encrypted save")
        self.assertEqual(sk.open_body(bytes(d[:400]), self.KEYS, c), "Data blob is too short")
        wrong_len = bytearray(d)
        struct.pack_into("<I", wrong_len, 24, sk.HEADER_LEN + len(self.PLAIN) - 1)
        sk.fix_header_hash(wrong_len)
        self.assertEqual(sk.open_body(bytes(wrong_len), self.KEYS, c), "The captured key does not open this save")


class SaveFolder(TempHome):
    """test_save_viewer's Folder layout, without its tests."""
    def setUp(self):
        super().setUp()
        self.save_root = self.root / "data" / "nativ64"
        self.gs = self.save_root / "game.gamesave"
        self.prov = self.gs / tv.USER / CONFIG
        self.prov.mkdir(parents=True)

    put = tv.Folder.put
    snapshot = tv.Folder.snapshot


class Folder(SaveFolder):
    PLAIN = bytes(random.Random(11).randrange(256) for _ in range(3001))

    def test_check_root_opens_gameplay_saves_only(self):
        self.put(b"SARC0001", slot_file(b"SARC0001", self.PLAIN))
        self.put(b"SARC0002", slot_file(b"SARC0002", self.PLAIN, obj=OTHER))
        self.put(b"SETTINGS", tv.save_file(b"SETTINGS", "settings"))
        before = self.snapshot()
        results = sk.check_root(self.save_root, "game", CONFIG, sk.KeyFile(STAMP, {1: KEY}), cipher())
        self.assertEqual([(r.reference, r.ok, r.status) for r in results],
                         [("Save 1", True, sk.OPENS), ("Save 2", False, "The captured key does not open this save")])
        self.assertEqual(self.snapshot(), before)
        text = "\n".join(f"{r.provider} {r.reference} {r.status}" for r in results)
        self.assertNotIn(tv.LABEL, text)
        self.assertNotIn(tv.USER, text)

    def test_view_saves_shows_opened_saves(self):
        self.put(b"SARC0001", slot_file(b"SARC0001", self.PLAIN))
        self.put(b"SARC0002", slot_file(b"SARC0002", self.PLAIN, obj=OTHER))
        exe = fake_exe(self.root / "game.exe")
        write_key_file(sk.key_path(self.save_root, "game"), key_file({1: KEY}))
        status = sk.kept_status(self.save_root, "game", CONFIG, exe)
        self.assertEqual(status, {("Play runs", "Save 1"): sk.OPENS})
        rows = sv.scan(self.save_root, "game", CONFIG)
        sv._key_checked(rows, status)
        self.assertEqual([r.status for r in rows], [sk.OPENS, sp.HEADER_OK])
        # another version of the game: nothing shown as opened
        self.assertEqual(sk.kept_status(self.save_root, "game", CONFIG, fake_exe(self.root / "o.exe", stamp=(1, 2))), {})

    def test_keys_are_never_listed_backed_up_or_restored_over(self):
        self.put(b"SARC0001", slot_file(b"SARC0001", self.PLAIN))
        kf = sk.key_path(self.save_root, "game")
        write_key_file(kf, key_file({1: KEY}))
        self.assertNotIn(sk.KEYS_DIR, [e.path.split("/")[0] for e in saves.listing(self.save_root)])
        self.assertNotIn(sk.KEYS_DIR, [p.name for p in saves.top_items(self.save_root)])
        backup = saves.backup(self.save_root, self.save_root / saves.BACKUPS)
        self.assertFalse((backup / sk.KEYS_DIR).exists())
        self.assertFalse(any(KEY in p.read_bytes() for p in backup.rglob("*") if p.is_file()))
        saves.restore(self.save_root, self.save_root / saves.BACKUPS, backup, lambda: False)
        self.assertEqual(sk.load(kf).keys[1], KEY)



class Reports(TempHome):
    def test_log_zip_and_issue_report_never_take_a_key(self):
        run = self.paths.state / "nativ64-run-KEYSAA"
        run.mkdir(parents=True)
        (run / "title.log").write_text("nativ64-title: save keys: captured (aes load 32 bytes; tag key not capturable)\n")
        (run / "run.env").write_text(f"{sk.CAPTURE_ENV}={self.home}/.local/share/nativ64/save-keys/game.keys.new\n")
        kf = self.home / ".local/share/nativ64/save-keys/game.keys"
        write_key_file(kf, key_file({1: KEY}))
        (run / "game.keys").write_bytes(kf.read_bytes())
        (run / "keys.log").symlink_to(kf)
        dest, put = ziplogs.write(self.paths)
        names = [n for n, _ in put]
        self.assertEqual(sorted(names), ["kernel/gpu-driver.log", "nativ64-run-KEYSAA/run.env", "nativ64-run-KEYSAA/title.log"])
        with zipfile.ZipFile(dest) as z:
            for n in z.namelist():
                self.assertNotIn(KEY, z.read(n))
        from nativ64_launcher import issue_report
        text = issue_report.diagnostics(self.paths)
        self.assertNotIn("game.keys", text)
        self.assertNotIn(KEY.hex(), text)


class Capture(TempHome):
    def test_capture_outcome(self):
        self.assertEqual(sk.capture_outcome("x\nnativ64-title: save keys: captured (aes load 32 bytes)\n")[0], "captured")
        # Logs of runs from before the runner's crate was renamed.
        self.assertEqual(sk.capture_outcome("nativ64-larp: save keys: captured (aes load 32 bytes)\n")[0], "captured")
        self.assertEqual(sk.capture_outcome("nativ64-title: save keys: not captured: this is not the reviewed game build"),
                         ("failed", "this is not the reviewed game build"))
        self.assertEqual(sk.capture_outcome("nothing")[0], "missing")

    def test_play_once_adds_the_capture_to_that_run_only(self):
        c, _ = self.core()
        seen = {}

        def start(make, diffs, base_env=None, keep_input=()):
            seen["c"] = make("run")
            return SimpleNamespace(log=self.root / "x.log")

        with patch.object(c.runner, "start", start):
            c.play({sk.CAPTURE_ENV: "/k/game.keys.new"})
            self.assertEqual(seen["c"].set[sk.CAPTURE_ENV], "/k/game.keys.new")
            c.play()
            self.assertNotIn(sk.CAPTURE_ENV, seen["c"].set)
        self.assertNotIn(sk.CAPTURE_ENV, c.store.values())


class Guide(SaveFolder):
    PLAIN = bytes(random.Random(13).randrange(256) for _ in range(2999))

    def setUp(self):
        super().setUp()
        self.exe = fake_exe(self.root / "game.exe")
        self.key = sk.key_path(self.save_root, "game")
        self.up = False
        self.started: list[dict] = []
        self.log = self.root / "title.log"
        self.put(b"SARC0003", slot_file(b"SARC0003", self.PLAIN))

    def wizard(self, runner_writes=True, line="nativ64-title: save keys: captured (aes load 32 bytes)"):
        def start_play(env):
            self.started.append(env)
            self.up = True
            if runner_writes:
                write_key_file(Path(env[sk.CAPTURE_ENV]), key_file({1: KEY}))
            self.log.write_text(line + "\n")
            return SimpleNamespace(log=self.log)

        w = kw.SaveKeysWizard(self.key, lambda: self.up, lambda: "Backed up to x", start_play,
                              kw.make_verify(self.save_root, "game", CONFIG, self.exe))
        self.addCleanup(w.deleteLater)
        return w

    def finish(self, w, timeout=10):
        self.up = False
        w._tick()
        end = time.time() + timeout
        while w.checking and time.time() < end:
            time.sleep(0.02)
            w._tick()
        self.assertFalse(w.checking)

    def test_guided_capture_verifies_and_keeps_the_key(self):
        w = self.wizard()
        self.assertFalse(w.check_btn.isVisible() and w.check_btn.isVisibleTo(w))
        w.go(1)
        self.assertFalse(w.next_btn.isEnabled())
        w.backup_btn.click()
        self.assertTrue(w.next_btn.isEnabled())
        w.go(2)
        w.start_btn.click()
        self.assertEqual(list(self.started[0]), [sk.CAPTURE_ENV])
        self.assertTrue(self.started[0][sk.CAPTURE_ENV].endswith("game.keys.new"))
        self.assertFalse(w.start_btn.isEnabled())
        self.finish(w)
        self.assertEqual(w.result, kw.VERIFIED)
        self.assertEqual(w.slots.topLevelItemCount(), 1)
        self.assertEqual(sk.load(self.key).keys[1], KEY)
        self.assertEqual(os.stat(self.key).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(self.key.parent).st_mode & 0o777, 0o700)
        self.assertFalse(w.new_file.exists())

    def test_a_missing_capture_line_keeps_nothing(self):
        w = self.wizard(runner_writes=False, line="the game closed")
        w.go(2)
        w.start_btn.click()
        self.finish(w)
        self.assertEqual(w.headline.text(), "No keys were captured")
        self.assertFalse(self.key.exists())
        self.assertTrue(w.retry_btn.isVisibleTo(w))

    def test_a_refused_capture_says_why(self):
        w = self.wizard(runner_writes=False,
                        line="nativ64-title: save keys: not captured: this is not the reviewed game build")
        w.go(2)
        w.start_btn.click()
        self.finish(w)
        self.assertIn("this is not the reviewed game build", w.explain.text())

    def test_a_key_that_opens_nothing_is_not_kept(self):
        write_key_file(self.key, key_file({1: KEY}))
        w = self.wizard(runner_writes=False)

        def start_play(env):
            self.up = True
            write_key_file(Path(env[sk.CAPTURE_ENV]), key_file({1: OTHER}))
            self.log.write_text("nativ64-title: save keys: captured (aes load 32 bytes)\n")
            return SimpleNamespace(log=self.log)

        w.start_play = start_play
        w.go(2)
        w.start_btn.click()
        self.finish(w)
        self.assertEqual(w.headline.text(), "No save opened with the captured key")
        self.assertEqual(sk.load(self.key).keys[1], KEY)  # the kept key is untouched
        self.assertFalse(w.new_file.exists())

    def test_game_already_running(self):
        self.up = True
        w = self.wizard()
        w.go(2)
        self.assertFalse(w.start_btn.isEnabled())
        self.assertEqual(w.run_status.text(), kw.RUN_UP)
        w.start()
        self.assertEqual(self.started, [])

    def test_check_the_kept_keys(self):
        write_key_file(self.key, key_file({1: KEY}))
        w = self.wizard()
        w.go(0)
        self.assertTrue(w.check_btn.isVisibleTo(w))
        w.check_kept()
        self.finish(w)
        self.assertEqual(w.result, kw.VERIFIED)
        write_key_file(self.key, key_file({1: KEY}, stamp=(1, 1)))
        w.check_kept()
        self.finish(w)
        self.assertIn("another version", w.explain.text())

    def test_an_old_style_capture_is_refused_plainly(self):
        w = self.wizard(runner_writes=False)

        def start_play(env):
            self.up = True
            write_key_file(Path(env[sk.CAPTURE_ENV]), key_file({1: bytes(32)}))
            self.log.write_text("nativ64-title: save keys: captured (aes load 32 bytes)\n")
            return SimpleNamespace(log=self.log)

        w.start_play = start_play
        w.go(2)
        w.start_btn.click()
        self.finish(w)
        self.assertEqual(w.headline.text(), "The keys cannot be used")
        self.assertIn("not the game's key object", w.explain.text())
        self.assertFalse(self.key.exists())

    def test_both_directions_verified_and_disagreement_refused(self):
        write_key_file(self.key, key_file({0: SAVE_OBJ, 1: LOAD_OBJ}))
        w = self.wizard()
        w.check_kept()
        self.finish(w)
        self.assertEqual(w.result, kw.VERIFIED)
        other_save = struct.pack("<I", crypto.OBJECT_MAGIC[0]) + OTHER[4:]
        write_key_file(self.key, key_file({0: other_save, 1: LOAD_OBJ}))
        w.check_kept()
        self.finish(w)
        self.assertIn("disagree", w.explain.text())

    def test_no_key_bytes_in_any_output(self):
        import contextlib
        import logging
        write_key_file(self.key, key_file({0: SAVE_OBJ, 1: LOAD_OBJ}))
        out, err, logged = io.StringIO(), io.StringIO(), io.StringIO()
        handler = logging.StreamHandler(logged)
        root = logging.getLogger()
        root.addHandler(handler)
        old = root.level
        root.setLevel(logging.DEBUG)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                w = self.wizard()
                w.check_kept()
                self.finish(w)
                status = sk.kept_status(self.save_root, "game", CONFIG, self.exe)
                text = " ".join((w.headline.text(), w.explain.text(), repr(status)))
        finally:
            root.removeHandler(handler)
            root.setLevel(old)
        everything = out.getvalue() + err.getvalue() + logged.getvalue() + text
        for secret in (LOAD_OBJ[4:36], SAVE_OBJ[244:276], STATIC[:32], STATIC[4096:4128], IV):
            self.assertNotIn(secret.hex(), everything)
            self.assertNotIn(repr(secret)[2:40], everything)

    def test_saves_page_opens_the_guide(self):
        from nativ64_launcher import gui
        self.with_xdg()
        c, _ = self.core()
        game = self.fake_game(installed=True)
        (game / "MicrosoftGame.config").write_text(
            '<Game><TitleId>ABCDEF12</TitleId><ExecutableList><Executable Name="game.exe"/>'
            '</ExecutableList></Game>')
        page = gui.SavesPage(c, lambda: False)
        with patch.object(kw.SaveKeysWizard, "show", lambda self: None):
            page.keys_btn.click()
        self.assertEqual(page.keys_wizard.key_file, sk.key_path(c.save_root(), "game"))
        page.keys_wizard.deleteLater()
        page.deleteLater()


if __name__ == "__main__":
    unittest.main()
