"""Build a single self-contained Colab notebook with ep_bitnet_colab.zip embedded."""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    nb = json.loads((ROOT / "EP_BitNet_Paper_Colab.ipynb").read_text(encoding="utf-8"))
    b64_zip = base64.b64encode((ROOT / "ep_bitnet_colab.zip").read_bytes()).decode("ascii")
    chunks = [b64_zip[i : i + 120] for i in range(0, len(b64_zip), 120)]
    b64_literal = "(\n" + "\n".join(f'    "{c}"' for c in chunks) + "\n)"

    cell2_code = (
        "# [Step 2] 一体化自动解压内置源码包（无需二次上传，并自动备份到 Google Drive）\n"
        "import base64, os, shutil, zipfile\n"
        "from pathlib import Path\n\n"
        "WORK_DIR = Path('/content/ep_bitnet_exp')\n"
        "DRIVE_ZIP = Path('/content/drive/MyDrive/ep_bitnet_paper/ep_bitnet_colab.zip')\n\n"
        f"B64_ZIP = {b64_literal}\n\n"
        "DRIVE_ZIP.parent.mkdir(parents=True, exist_ok=True)\n"
        "DRIVE_ZIP.write_bytes(base64.b64decode(B64_ZIP))\n\n"
        "if WORK_DIR.exists():\n"
        "    shutil.rmtree(WORK_DIR)\n"
        "WORK_DIR.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(DRIVE_ZIP, 'r') as zf:\n"
        "    zf.extractall(WORK_DIR)\n\n"
        "os.chdir(WORK_DIR)\n"
        "print('一体化源码包已解压并备份至 Drive:', DRIVE_ZIP)\n"
        "print('工作目录就绪:', os.getcwd())\n"
        "print('文件列表:', sorted(p.name for p in WORK_DIR.iterdir()))\n"
    )

    nb["cells"][2]["source"] = [line + "\n" for line in cell2_code.splitlines()]
    out = ROOT / "EP_BitNet_Paper_Colab_AllInOne.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
