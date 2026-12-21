from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
lines=(root/'SHA256SUMS').read_text().splitlines()
for line in lines:
    digest,name=line.split('  ',1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
        raise ValueError('File changed: '+name)
print('Verified',len(lines),'files')
