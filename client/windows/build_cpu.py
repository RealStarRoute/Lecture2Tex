"""Build CPU runtime using matching Windows CPU wheels (torch, torchvision, torchaudio)."""
import sys
from pathlib import Path
import zipfile

def build(runtime, wheels, dest):
    prefix = "python/Lib/site-packages/"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as out:
        with zipfile.ZipFile(runtime) as z:
            for item in z.infolist():
                n = item.filename
                if n.startswith(prefix):
                    top = n[len(prefix):].split("/")[0]
                    if top.startswith(("torch", "torio", "nvidia", "triton", "qwen_asr", "gradio", "nagisa")):
                        continue
                if not n.endswith((".lib", ".pdb", ".pyc")):
                    out.writestr(n, z.read(item))
        for name in ("torch", "torchvision", "torchaudio"):
            with zipfile.ZipFile(Path(wheels)/(name+".whl")) as z:
                for n in z.namelist():
                    if not n.endswith((".lib", ".pdb", ".pyc")) and "/include/" not in n:
                        out.writestr(prefix+n, z.read(n))

if __name__ == "__main__":
    build(*sys.argv[1:])
