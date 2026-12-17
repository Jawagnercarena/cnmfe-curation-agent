"""Look for text inside a -v7 .mat file without MATLAB (read-only).

Usage: mat_find_text.py <mat file> <text> [<text> ...]

A -v7 .mat file is a 128-byte header followed by data elements, most of them
zlib-compressed.  This inflates every compressed element and looks for each
text as 8-bit characters and as 16-bit characters (MATLAB stores char arrays
either way), then prints the readable text around every hit.  It does not
parse the variables: it answers "does this file hold that path anywhere",
which is enough for a Sources2D object that scipy cannot open.
"""
import struct
import sys
import zlib
from pathlib import Path


def elements(raw):
    pos = 128
    while pos + 8 <= len(raw):
        dtype, nbytes = struct.unpack_from("<II", raw, pos)
        if dtype >> 16:                      # small data element: 4-byte tag, 4 bytes of data
            pos += 8
            continue
        body = raw[pos + 8:pos + 8 + nbytes]
        yield dtype, body
        pos += 8 + nbytes
        if dtype != 15 and nbytes % 8:
            pos += 8 - nbytes % 8


def around(buf, at, wide, step):
    lo = max(at % step, at - 60 * step)          # same parity as the hit for 16-bit text
    hi = min(len(buf), at + wide + 160 * step)
    chunk = buf[lo:hi:step]
    return "".join(chr(c) if 32 <= c < 127 else "." for c in chunk)


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = Path(argv[0])
    raw = path.read_bytes()
    print(f"{path}: {len(raw)} bytes; header: {raw[:60].decode('ascii', 'replace').strip()}")
    n_el = n_z = 0
    total = 0
    hits = {t: 0 for t in argv[1:]}
    for dtype, body in elements(raw):
        n_el += 1
        if dtype == 15:
            n_z += 1
            try:
                data = zlib.decompress(body)
            except zlib.error as exc:
                print(f"  element {n_el}: cannot inflate ({exc})")
                continue
        else:
            data = body
        total += len(data)
        for text in argv[1:]:
            for enc, step in (("ascii", 1), ("utf-16-le", 2)):
                needle = text.encode(enc)
                at = data.find(needle)
                while at >= 0:
                    hits[text] += 1
                    if hits[text] <= 12:
                        print(f"  element {n_el}, '{text}' as {8 * step}-bit text at byte {at}: "
                              f"...{around(data, at, len(needle), step)}...")
                    at = data.find(needle, at + len(needle))
    print(f"  elements {n_el}, compressed {n_z}, {total} bytes after inflating")
    for text, n in hits.items():
        print(f"  '{text}': {n} hit(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
