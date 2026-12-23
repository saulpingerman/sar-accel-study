"""Fetch only the SICD XML of a public SICD NITF by HTTP range requests: the NITF file header (parsed with FastSAR's
NITF header reader) gives the segment lengths, and the first data extension segment's data (the SICD XML) is fetched
and written as <out>.xml for FastSAR's SICD reader. No image data is downloaded.
    python -I fetch_sicd_xml.py <url> <out.xml>"""
import io, os, sys, subprocess
sys.path.insert(0, os.environ['FASTSAR_SRC'])
from fastsar import _nitf

url, out = sys.argv[1:3]


def get(a, b):
    return subprocess.run(['curl', '-s', '-r', f'{a}-{b - 1}', url], capture_output=True, check=True).stdout


head = get(0, 4096)
hl = int(head[354:360])
if hl > len(head):
    head = get(0, hl)
h, sizes = _nitf._file_header(io.BytesIO(head))
off = hl + sum(a + b for a, b in sizes['image']) + sum(a + b for a, b in sizes['graphic']) + sum(a + b for a, b in sizes['text'])
ldsh, ld = sizes['des'][0]
sub = get(off, off + ldsh)
assert sub[:2] == b'DE', sub[:40]
xml = get(off + ldsh, off + ldsh + ld)
assert b'SICD' in xml[:2000], xml[:200]
open(out, 'wb').write(xml)
print(out, len(xml), 'bytes; DES subheader', sub[2:27])
