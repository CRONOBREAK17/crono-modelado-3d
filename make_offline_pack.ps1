# Arma un paquete para instalar CRONO MODELADO 3D en una PC SIN INTERNET (llevarlo en USB o disco).
#
# Se ejecuta en una PC CON internet (no necesita NVIDIA). Deja en <Dest>\CRONO MODELADO 3D\ la app
# completa más una carpeta offline\ con todo lo que el motor de IA bajaría de internet:
#   offline\bin\uv.exe            instalador de Python (uv)
#   offline\python\cpython-3.10   Python portátil (y 3.11 si se incluye UniRig)
#   offline\wheels\gpu\           PyTorch CUDA 12.4 y todas las librerías del motor (archivos .whl)
#   offline\wheels\unirig\        lo mismo para UniRig (opcional)
#   offline\installers\           CUDA Toolkit 12.4, Visual Studio Build Tools (C++) y Git (opcional)
#   vendor\                       código de Hunyuan3D 2 / 2.1, Stable Fast 3D y UniRig
#   models\                       los modelos ya descargados (opcional)
# En la PC sin internet: copia la carpeta, abre la app y en Requisitos instala «Motor de IA»:
# setup_gpu.ps1 ve la carpeta offline\ y no usa internet.
#
# Uso: powershell -ExecutionPolicy Bypass -File .\make_offline_pack.ps1 -Dest E:\CRONO3D [-Models] [-UniRig] [-Installers]
param(
    [Parameter(Mandatory = $true)][string]$Dest,
    [switch]$Models,       # copiar también la carpeta de modelos descargados
    [switch]$UniRig,       # incluir el entorno de UniRig (rig con IA, ~4 GB más)
    [switch]$Installers,   # incluir instaladores de CUDA 12.4, VS Build Tools y Git (~7 GB)
    [switch]$SkipSF3D,
    [switch]$NoGpu,        # sin librerías del motor de IA CUDA
    [switch]$NoBlender,    # sin Blender (tools\)
    [string]$ModelList,    # archivo con rutas (relativas a -ModelsDir) de los modelos a copiar
    [string]$ModelsDir,
    [switch]$ModelsInPlace # los modelos ya están en la misma memoria: no copiarlos, apuntar a ellos
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$App = Join-Path $Dest "CRONO MODELADO 3D"
$Off = Join-Path $App "offline"
$Cu = "https://download.pytorch.org/whl/cu124"

function Step($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }
function Fail($t) { Write-Host "ERROR: $t" -ForegroundColor Red; exit 1 }
function Check($what) { if ($LASTEXITCODE -ne 0) { Fail $what } }

Step "Preparando la carpeta del paquete"
if ((Resolve-Path $Root).Path.TrimEnd('\') -eq [IO.Path]::GetFullPath($App).TrimEnd('\')) { Fail "El destino no puede ser la carpeta de la app." }
New-Item -ItemType Directory -Force $Off, "$Off\bin", "$Off\python", "$Off\wheels" | Out-Null
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
$HasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
try {
    $free = [math]::Round((Get-PSDrive ([IO.Path]::GetPathRoot($Dest).Substring(0, 1))).Free / 1GB, 1)
    Write-Host "Libre en el destino: $free GB (el paquete ocupa ~8 GB, ~15 GB con instaladores, más los modelos)"
} catch { }

Step "Copiando la app"
# robocopy sigue las uniones (tools\ con Blender). Se dejan fuera entornos, datos y modelos.
robocopy $Root $App /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 `
    /XD .venv .venv_cpu .venv_unirig "$Root\data" "$Root\models" dist build offline .git __pycache__ .pytest_cache $(if ($NoBlender) { "tools" }) `
    /XF *.pyc | Out-Null
if ($LASTEXITCODE -ge 8) { Fail "No se pudo copiar la app (robocopy $LASTEXITCODE)." }
$global:LASTEXITCODE = 0

Step "Python portátil y uv"
Copy-Item -Force (Get-Command uv).Source "$Off\bin\uv.exe"
$pyVersions = @()
if (-not $NoGpu) { $pyVersions += "3.10" }
if ($UniRig) { $pyVersions += "3.11" }
foreach ($v in $pyVersions) {
    uv python install $v; Check "uv no pudo instalar Python $v"
    $exe = (uv python find $v).Trim()
    $src = Split-Path $exe
    $dst = Join-Path "$Off\python" "cpython-$v"
    if (-not (Test-Path "$dst\python.exe")) { robocopy $src $dst /E /NFL /NDL /NJH /NJS /NP | Out-Null; $global:LASTEXITCODE = 0 }
    Write-Host "Python $v -> $dst"
}

Step "Código de los modelos (vendor)"
$Vendor = Join-Path $App "vendor"
New-Item -ItemType Directory -Force $Vendor | Out-Null
$repos = [ordered]@{}
if (-not $NoGpu) {
    $repos["Hunyuan3D-2"] = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
    $repos["Hunyuan3D-2.1"] = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"
}
if (-not $SkipSF3D -and -not $NoGpu) { $repos["stable-fast-3d"] = "https://github.com/Stability-AI/stable-fast-3d.git" }
if ($UniRig) { $repos["UniRig"] = "https://github.com/VAST-AI-Research/UniRig.git" }
foreach ($name in $repos.Keys) {
    $d = Join-Path $Vendor $name
    if (Test-Path $d) { Write-Host "$name ya está"; continue }
    if ($HasGit) {
        # core.longpaths: Hunyuan3D-2.1 trae rutas de más de 260 caracteres.
        git -c core.longpaths=true clone --depth 1 $repos[$name] $d
        if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force $d -ErrorAction SilentlyContinue; Fail "git clone $name" }
        continue
    }
    # Sin Git: se baja el .zip de GitHub y se descomprime.
    $zip = Join-Path $env:TEMP "crono3d_$name.zip"
    $url = ($repos[$name] -replace '\.git$', '') + "/archive/HEAD.zip"
    curl.exe -L --fail --retry 3 -o $zip $url; Check "descarga de $name"
    $x = Join-Path $env:TEMP "crono3d_x_$name"
    if (Test-Path $x) { Remove-Item -Recurse -Force $x }
    Expand-Archive $zip $x
    Move-Item (Get-ChildItem $x -Directory | Select-Object -First 1).FullName $d
    Remove-Item -Recurse -Force $x, $zip
}

# Requisitos de un repo sin torch (se baja aparte, versión CUDA) ni paquetes que no aplican.
function Clean-Reqs($file, $skip, $out) {
    Get-Content $file | Where-Object {
        $_ -notmatch "^\s*($skip)\b" -and $_ -notmatch '^\s*(--extra-index-url|--index-url|-e |\./|\.\\)' -and $_.Trim() -ne ""
    } | Set-Content -Encoding ascii $out
}

function Get-Wheels($py, $dir, [string[]]$pipArgs) {
    & $py -m pip download --dest $dir --find-links $dir --extra-index-url $Cu --progress-bar off @pipArgs
    Check "pip download $($pipArgs -join ' ')"
}

# Los paquetes que sólo vienen como código fuente se convierten aquí en .whl (si se puede).
function Build-Sdists($py, $dir) {
    Get-ChildItem $dir -File | Where-Object { $_.Name -match '\.(tar\.gz|zip)$' } | ForEach-Object {
        & $py -m pip wheel --no-deps --wheel-dir $dir $_.FullName 2>&1 | Out-Null
        if ($LASTEXITCODE -eq 0) { Remove-Item $_.FullName } else { Write-Host "Se queda como código fuente: $($_.Name)" }
    }
    $global:LASTEXITCODE = 0
}

$Tmp = Join-Path $env:TEMP "crono3d_pack"
New-Item -ItemType Directory -Force $Tmp | Out-Null

$W = Join-Path $Off "wheels\gpu"
if (-not $NoGpu) {
Step "Librerías del motor de IA (PyTorch CUDA 12.4 y demás, ~6 GB)"
New-Item -ItemType Directory -Force $W | Out-Null
$v310 = Join-Path $Tmp "venv310"
if (-not (Test-Path "$v310\Scripts\python.exe")) { uv venv $v310 --python 3.10 --seed; Check "venv 3.10" }
$P = "$v310\Scripts\python.exe"
$cons = Join-Path $Tmp "constraints_gpu.txt"
"torch==2.5.1+cu124`ntorchvision==0.20.1+cu124`ntorchaudio==2.5.1+cu124" | Set-Content -Encoding ascii $cons
Get-Wheels $P $W @("torch==2.5.1+cu124", "torchvision==0.20.1+cu124", "torchaudio==2.5.1+cu124", "pip", "setuptools", "wheel")
Get-Wheels $P $W @("-c", $cons, "-r", (Join-Path $Root "requirements-server.txt"))
$sets = @("Hunyuan3D-2", "Hunyuan3D-2.1")
if (-not $SkipSF3D) { $sets += "stable-fast-3d" }
foreach ($s in $sets) {
    $req = Join-Path $Vendor "$s\requirements.txt"
    if (-not (Test-Path $req)) { continue }
    $clean = Join-Path $Tmp "req_$s.txt"
    Clean-Reqs $req "torch|torchvision|torchaudio|bpy|cupy" $clean
    Write-Host "Requisitos de $s"
    Get-Wheels $P $W @("-c", $cons, "-r", $clean)
}
Get-Wheels $P $W @("-c", $cons, "diffusers", "transformers", "accelerate", "rembg[gpu]", "onnxruntime-gpu",
                   "huggingface_hub", "pybind11", "ninja", "spandrel", "einops", "jaxtyping", "typeguard",
                   "peft", "omegaconf", "scikit-image")
Get-Wheels $P $W @("-c", $cons, "absl-py", "flatbuffers", "matplotlib", "opencv-python-headless")
Get-Wheels $P $W @("--no-deps", "mediapipe==1.3.0")
Build-Sdists $P $W
}

if ($UniRig) {
    Step "Librerías de UniRig (Python 3.11)"
    $WU = Join-Path $Off "wheels\unirig"
    New-Item -ItemType Directory -Force $WU | Out-Null
    $v311 = Join-Path $Tmp "venv311"
    if (-not (Test-Path "$v311\Scripts\python.exe")) { uv venv $v311 --python 3.11 --seed; Check "venv 3.11" }
    $P11 = "$v311\Scripts\python.exe"
    $consU = Join-Path $Tmp "constraints_unirig.txt"
    "torch==2.5.1+cu124`ntorchvision==0.20.1+cu124`nnumpy==1.26.4" | Set-Content -Encoding ascii $consU
    Get-Wheels $P11 $WU @("torch==2.5.1+cu124", "torchvision==0.20.1+cu124", "pip", "setuptools", "wheel")
    $clean = Join-Path $Tmp "req_unirig.txt"
    Clean-Reqs (Join-Path $Vendor "UniRig\requirements.txt") "torch|torchvision|torchaudio|flash[-_]attn|spconv" $clean
    Get-Wheels $P11 $WU @("-c", $consU, "-r", $clean)
    Get-Wheels $P11 $WU @("-c", $consU, "spconv-cu124", "numpy==1.26.4", "huggingface_hub")
    Get-Wheels $P11 $WU @("-c", $consU, "torch_scatter", "torch_cluster", "-f", "https://data.pyg.org/whl/torch-2.5.0+cu124.html")
    Build-Sdists $P11 $WU
}

if ($Installers) {
    Step "Instaladores: CUDA 12.4, Visual Studio Build Tools y Git (~7 GB)"
    $I = Join-Path $Off "installers"
    New-Item -ItemType Directory -Force $I | Out-Null
    $cuda = Join-Path $I "cuda_12.4.0_551.61_windows.exe"
    if (-not (Test-Path $cuda)) {
        curl.exe -L --fail --retry 5 -C - -o "$cuda.part" "https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_551.61_windows.exe"
        Check "descarga de CUDA 12.4"
        Move-Item "$cuda.part" $cuda
    }
    $vsb = Join-Path $I "vs_BuildTools.exe"
    if (-not (Test-Path $vsb)) { curl.exe -L --fail -o $vsb "https://aka.ms/vs/17/release/vs_BuildTools.exe"; Check "descarga de VS Build Tools" }
    $layout = Join-Path $I "vs_layout"
    if (-not (Test-Path "$layout\vs_setup.exe")) {
        Write-Host "Bajando Visual Studio Build Tools con C++ para instalar sin internet (tarda)…"
        $p = Start-Process -FilePath $vsb -Wait -PassThru -ArgumentList @(
            "--layout", "`"$layout`"", "--add", "Microsoft.VisualStudio.Workload.VCTools", "--includeRecommended",
            "--lang", "en-US", "--passive", "--wait")
        if ($p.ExitCode -ne 0) { Write-Host "AVISO: VS Build Tools terminó con código $($p.ExitCode)" -ForegroundColor Yellow }
    }
    $rel = Invoke-RestMethod "https://api.github.com/repos/git-for-windows/git/releases/latest" -Headers @{ "User-Agent" = "crono3d" }
    $asset = $rel.assets | Where-Object { $_.name -match '^Git-[\d.]+-64-bit\.exe$' } | Select-Object -First 1
    if ($asset -and -not (Test-Path (Join-Path $I $asset.name))) {
        curl.exe -L --fail -o (Join-Path $I $asset.name) $asset.browser_download_url; Check "descarga de Git"
    }
    @"
Instalar en este orden en la PC sin internet (como administrador):
1. Driver NVIDIA (bájalo aparte para tu tarjeta en https://www.nvidia.com/es-la/drivers/ si no lo tienes).
2. vs_layout\vs_setup.exe  (marca "Desarrollo de escritorio con C++" si lo pide).
   Sin internet: vs_layout\vs_BuildTools.exe --noweb --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
3. cuda_12.4.0_551.61_windows.exe
4. Git-*-64-bit.exe  (sólo hace falta para UniRig)
Después abre CRONO MODELADO 3D -> Requisitos -> instala «Motor de IA».
"@ | Set-Content -Encoding utf8 (Join-Path $I "LEEME.txt")
}

$M = if ($ModelsDir) { $ModelsDir } elseif ($env:CRONO3D_MODELS) { $env:CRONO3D_MODELS } else { Join-Path $Root "models" }
if ($ModelsInPlace -and ($ModelList -or $Models)) {
    Step "Usando los modelos que ya están en esta memoria"
    $full = [IO.Path]::GetFullPath($M).TrimEnd('\') + '\'
    $from = [IO.Path]::GetFullPath($App).TrimEnd('\') + '\'
    $rel = [Uri]::UnescapeDataString(([Uri]$from).MakeRelativeUri([Uri]$full).ToString()).Replace('/', '\').TrimEnd('\')
    if ($ModelList) {
        foreach ($r in (Get-Content $ModelList | Where-Object { $_.Trim() })) {
            if (-not (Test-Path (Join-Path $M $r))) { Fail "Falta el modelo $(Join-Path $M $r)" }
        }
    }
    $sf = Join-Path $App "data\settings.json"
    New-Item -ItemType Directory -Force (Split-Path $sf) | Out-Null
    $cfg = @{}
    if (Test-Path $sf) { (Get-Content $sf -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $cfg[$_.Name] = $_.Value } }
    $cfg["models_dir"] = $rel
    $cfg | ConvertTo-Json | Set-Content -Encoding utf8 $sf
    Write-Host "Modelos: $M (la app los busca en $rel). Lleva las dos carpetas juntas."
    $ModelList = $null; $Models = $false
}
if ($ModelList) {
    Step "Copiando los modelos elegidos"
    foreach ($rel in (Get-Content $ModelList | Where-Object { $_.Trim() })) {
        $src = Join-Path $M $rel
        $dst = Join-Path (Join-Path $App "models") $rel
        if (-not (Test-Path $src)) { Fail "Falta el modelo $src" }
        Write-Host "Modelo: $rel"
        if ((Get-Item $src).PSIsContainer) {
            robocopy $src $dst /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 /XF *.part | Out-Null
            if ($LASTEXITCODE -ge 8) { Fail "No se pudo copiar $rel (robocopy $LASTEXITCODE)." }
            $global:LASTEXITCODE = 0
        } else {
            New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
            Copy-Item -Force $src $dst
        }
    }
}
if ($Models) {
    Step "Copiando los modelos descargados"
    if (Test-Path $M) {
        robocopy $M (Join-Path $App "models") /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 /XF *.part | Out-Null
        if ($LASTEXITCODE -ge 8) { Fail "No se pudieron copiar los modelos (robocopy $LASTEXITCODE)." }
        $global:LASTEXITCODE = 0
    } else { Write-Host "No hay modelos en $M" }
}

Step "Comprobando el paquete"
$n = if (Test-Path $W) { (Get-ChildItem $W -File).Count } else { 0 }
$gb = [math]::Round(((Get-ChildItem $App -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum) / 1GB, 1)
if (-not $NoGpu -and -not (Get-ChildItem $W -Filter "torch-2.5.1+cu124*.whl")) { Fail "Falta PyTorch CUDA en el paquete." }
@{ created = (Get-Date).ToString("s"); wheels_gpu = $n; unirig = [bool]$UniRig; installers = [bool]$Installers; models = [bool]($Models -or $ModelList) } |
    ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $Off "paquete.json")
Write-Host "`nListo: $App ($gb GB, $n librerías)." -ForegroundColor Green
Write-Host "Copia esa carpeta a la PC sin internet, abre la app y en Requisitos instala «Motor de IA»."
