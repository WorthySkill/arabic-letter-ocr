"""Download AHCD, 16,800 handwritten Arabic letters by 60 writers (El-Sawy et al. 2017), about 5 MB."""
import io
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/mloey/Arabic-Handwritten-Characters-Dataset/master/"

if __name__ == "__main__":
    for name in ("Train Images 13440x32x32.zip", "Test Images 3360x32x32.zip"):
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(BASE + urllib.parse.quote(name), timeout=120).read()))
        out = Path("data") / name.split()[0].lower()
        out.mkdir(parents=True, exist_ok=True)
        for f in z.namelist():
            if f.lower().endswith(".png"):  # write by base name only, so no path inside the zip is trusted
                (out / Path(f).name).write_bytes(z.read(f))
        print(out, len(list(out.iterdir())), "letters")
