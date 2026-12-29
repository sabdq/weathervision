[CmdletBinding()]
param(
    [string]$DownloadsDir = "$env:USERPROFILE\Downloads",
    [string]$WorkDir = ".\work",
    [string]$OutDir = ".\data",
    [double]$TestRatio = 0.20,
    [int]$Seed = 42,
    # Adjust this mapping after checking which zip came from which Kaggle dataset:
    #   pratik2901  -> multiclass-weather-dataset
    #   somesh24    -> multiclass-images-for-weather-classification
    #   vijaygiitk  -> multiclass-weather-dataset
    [hashtable]$RenameMap = @{
        "archive(1).zip" = "kaggle_pratik2901_weather.zip"
        "archive(2).zip" = "kaggle_somesh24_weather.zip"
        "archive(3).zip" = "kaggle_vijaygiitk_weather.zip"
    }
)

$ErrorActionPreference = "Stop"

$sourcesRoot = Join-Path $WorkDir "sources"
$extractRoot = Join-Path $WorkDir "extracted"
New-Item -ItemType Directory -Force -Path $sourcesRoot, $extractRoot, $OutDir | Out-Null

# 1. Rename archives meaningfully (skip if already renamed)
$renamedPaths = @()
foreach ($entry in $RenameMap.GetEnumerator()) {
    $srcZip = Join-Path $DownloadsDir $entry.Key
    $dstZip = Join-Path $DownloadsDir $entry.Value

    if (Test-Path -LiteralPath $srcZip) {
        if (Test-Path -LiteralPath $dstZip) {
            throw "Target already exists: $dstZip"
        }
        Rename-Item -LiteralPath $srcZip -NewName $entry.Value
        Write-Host "Renamed: $($entry.Key) -> $($entry.Value)"
        $renamedPaths += $dstZip
    }
    elseif (Test-Path -LiteralPath $dstZip) {
        Write-Host "Already renamed: $($entry.Value)"
        $renamedPaths += $dstZip
    }
    else {
        Write-Warning "Missing archive: $srcZip"
    }
}

if ($renamedPaths.Count -eq 0) {
    throw "No archives found to process in $DownloadsDir"
}

# 2. Extract each archive into its own named folder
foreach ($zipPath in $renamedPaths) {
    $datasetName = [System.IO.Path]::GetFileNameWithoutExtension($zipPath)
    $targetExtract = Join-Path $extractRoot $datasetName
    if (Test-Path -LiteralPath $targetExtract) {
        Remove-Item -LiteralPath $targetExtract -Recurse -Force
    }
    Expand-Archive -LiteralPath $zipPath -DestinationPath $targetExtract -Force
    Write-Host "Extracted: $($zipPath) -> $targetExtract"
}

# 3. Run Python deduplication + stratified train/test split into exact data/ layout
$pyScript = Join-Path $WorkDir "build_dataset.py"
@'
import hashlib
import random
import shutil
import sys
from pathlib import Path
from PIL import Image

extracted_root = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
test_ratio = float(sys.argv[3])
seed = int(sys.argv[4])

CLASSES = ("cloudy", "rain", "shine", "sunrise")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

LABEL_MAP = {
    "cloudy": "cloudy",
    "cloud": "cloudy",
    "overcast": "cloudy",
    "rain": "rain",
    "rainy": "rain",
    "shine": "shine",
    "sunny": "shine",
    "clear": "shine",
    "sunrise": "sunrise",
    "dawn": "sunrise",
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def dhash(path: Path, size: int = 8) -> str | None:
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
            pixels = list(gray.getdata())
    except Exception:
        return None
    bits = []
    for r in range(size):
        row = r * (size + 1)
        for c in range(size):
            bits.append("1" if pixels[row + c] > pixels[row + c + 1] else "0")
    return "".join(bits)

# Ensure exact target skeleton exists even if a class has 0 matches
for split in ("train", "test"):
    for cls in CLASSES:
        (out_dir / split / cls).mkdir(parents=True, exist_ok=True)

seen_sha = set()
seen_dhash = set()
by_label = {cls: [] for cls in CLASSES}
total_scanned = 0
duplicates_skipped = 0

for src_dir in sorted(p for p in extracted_root.iterdir() if p.is_dir()):
    for folder in src_dir.rglob("*"):
        if not folder.is_dir():
            continue
        mapped = LABEL_MAP.get(folder.name.strip().lower())
        if not mapped:
            continue
        for img_path in sorted(folder.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in EXTS:
                continue
            total_scanned += 1
            digest = sha256_file(img_path)
            ph = dhash(img_path)
            if ph is None:
                duplicates_skipped += 1
                continue
            if digest in seen_sha or ph in seen_dhash:
                duplicates_skipped += 1
                continue
            seen_sha.add(digest)
            seen_dhash.add(ph)
            by_label[mapped].append((src_dir.name, img_path))

rng = random.Random(seed)
print(f"Scanned: {total_scanned} | Skipped/Duplicates: {duplicates_skipped}")
print("Class    | Train | Test")
print("---------+-------+-----")

for cls in CLASSES:
    items = by_label[cls]
    rng.shuffle(items)
    n_test = max(1, int(round(len(items) * test_ratio))) if len(items) > 1 else 0
    splits = {"test": items[:n_test], "train": items[n_test:]}
    for split_name, split_items in splits.items():
        dest_dir = out_dir / split_name / cls
        for idx, (src_name, src_path) in enumerate(split_items, start=1):
            ext = src_path.suffix.lower()
            dest = dest_dir / f"{cls}_{src_name}_{idx:04d}{ext}"
            shutil.copy2(src_path, dest)
    print(f"{cls:<8} | {len(splits['train']):>5} | {len(splits['test']):>4}")
'@ | Set-Content -LiteralPath $pyScript -Encoding UTF8

python $pyScript $extractRoot $OutDir $TestRatio $Seed
