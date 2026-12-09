# Instalación de los modelos de IA en la PC con NVIDIA (RTX 3060 12 GB).
#
# Requisitos previos (instálalos a mano antes):
#   1. Driver NVIDIA reciente.
#   2. CUDA Toolkit 12.4  -> https://developer.nvidia.com/cuda-12-4-0-download-archive
#   3. Visual Studio 2022 Build Tools con "Desarrollo de escritorio con C++".
#   4. Git y Blender 4.2 o superior.
#
# Uso (PowerShell, desde esta carpeta):
#   powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1
# La app (pantalla Requisitos) lo ejecuta sola y descarga los pesos por su cuenta.
# Se puede volver a ejecutar: salta lo que ya está hecho.
param(
    [switch]$SkipSF3D,          # no instalar Stable Fast 3D (necesita login en Hugging Face)
    [switch]$DownloadWeights    # descargar pesos ahora (si no, se bajan en el primer uso)
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Root = $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Vendor = Join-Path $Root "vendor"
# Paquete sin internet (make_offline_pack.ps1): si existe offline\wheels\gpu se instala todo desde ahí.
$Off = Join-Path $Root "offline"
$W = Join-Path $Off "wheels\gpu"
$Offline = Test-Path $W
$UvArgs = if ($Offline) { @("--offline", "--no-index", "--find-links", $W) } else { @() }
$PipArgs = if ($Offline) { "--no-index --find-links `"$W`"" } else { "" }
if ($Offline) { $env:Path = "$Off\bin;$env:Path"; Write-Host "Instalando SIN INTERNET desde $Off" -ForegroundColor Cyan }

function Step($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }
function Fail($t) { Write-Host "ERROR: $t" -ForegroundColor Red; exit 1 }
# Lo recién instalado (CUDA, Git, VS) pone su ruta en el PATH del sistema: se relee para no reabrir la app.
$env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User") + ";" + $env:Path
if ([Environment]::GetEnvironmentVariable("CUDA_PATH", "Machine")) { $env:CUDA_PATH = [Environment]::GetEnvironmentVariable("CUDA_PATH", "Machine") }

# ---------------------------------------------------------------- chequeos
Step "Verificando requisitos"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "No encuentro nvidia-smi. Instala el driver NVIDIA. (Para llevar todo a otra PC sin internet usa «Crear paquete sin internet» en Requisitos.)" }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if (-not $Offline -and -not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "Falta Git: https://git-scm.com/download/win" }
$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if (-not $nvcc) { Fail "Falta CUDA Toolkit (nvcc). Instala CUDA 12.4 y reabre PowerShell." }
& nvcc --version | Select-String "release"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { $null }
if (-not $vsPath) { Fail "Faltan las herramientas C++ de Visual Studio (Build Tools 2022, 'Desarrollo de escritorio con C++')." }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
Write-Host "Visual Studio C++: $vsPath"
$blender = Get-ChildItem "C:\Program Files\Blender Foundation\Blender*\blender.exe" -ErrorAction SilentlyContinue | Select-Object -Last 1
if ($blender) { Write-Host "Blender: $($blender.FullName)" } else { Write-Host "AVISO: Blender no encontrado; FBX, quads y rig no funcionarán hasta instalarlo." -ForegroundColor Yellow }
$free = [math]::Round((Get-PSDrive ($Root.Substring(0,1))).Free / 1GB, 1)
Write-Host "Espacio libre en la unidad: $free GB"
if ($free -lt 60) { Write-Host "AVISO: se recomiendan 80-100 GB libres para los pesos." -ForegroundColor Yellow }

# ---------------------------------------------------------------- Python
Step "Entorno Python 3.10"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
$needVenv = $true
if (Test-Path $Py) {
    $ver = & $Py -c "import sys;print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $ver -eq "3.10") { $needVenv = $false }
}
$PyBase = if ($Offline) { Join-Path $Off "python\cpython-3.10\python.exe" } else { "3.10" }
if ($needVenv) { uv venv .venv --python $PyBase --clear }
uv pip install --python $Py @UvArgs -r requirements-server.txt

Step "PyTorch 2.5.1 + CUDA 12.4"
if ($Offline) { uv pip install --python $Py @UvArgs torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 }
else { uv pip install --python $Py torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124 }
& $Py -c "import torch;assert torch.cuda.is_available(),'CUDA no disponible en torch';print('torch',torch.__version__,'GPU',torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { Fail "PyTorch no ve la GPU." }

# ---------------------------------------------------------------- repos
Step "Clonando modelos en vendor\"
New-Item -ItemType Directory -Force $Vendor | Out-Null
$repos = @{
    "Hunyuan3D-2"   = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
    "Hunyuan3D-2.1" = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"
}
if (-not $SkipSF3D) { $repos["stable-fast-3d"] = "https://github.com/Stability-AI/stable-fast-3d.git" }
foreach ($name in $repos.Keys) {
    $dst = Join-Path $Vendor $name
    if (Test-Path $dst) { Write-Host "$name ya existe" }
    elseif ($Offline) { Fail "El paquete no trae vendor\${name}: vuelve a crearlo." }
    else { git clone --depth 1 $repos[$name] $dst }
}

# Instala requirements de cada repo sin tocar la versión de torch.
function Install-Reqs($file) {
    if (-not (Test-Path $file)) { return }
    $tmp = Join-Path $env:TEMP ("crono3d_req_" + [guid]::NewGuid() + ".txt")
    Get-Content $file | Where-Object {
        $_ -notmatch '^\s*(torch|torchvision|torchaudio|bpy|cupy)\b' -and
        -not ($Offline -and $_ -match '^\s*(--extra-index-url|--index-url|\./|\.\\)')
    } | Set-Content -Encoding ascii $tmp
    uv pip install --python $Py @UvArgs -r $tmp
    Remove-Item $tmp
}

Step "Dependencias de los modelos"
Install-Reqs (Join-Path $Vendor "Hunyuan3D-2\requirements.txt")
Install-Reqs (Join-Path $Vendor "Hunyuan3D-2.1\requirements.txt")
uv pip install --python $Py @UvArgs diffusers transformers accelerate "rembg[gpu]" onnxruntime-gpu huggingface_hub pybind11 ninja spandrel einops jaxtyping typeguard peft omegaconf scikit-image
# Animación desde video: MediaPipe sin sus dependencias (traería opencv-contrib, que choca con el headless).
uv pip install --python $Py @UvArgs absl-py flatbuffers matplotlib opencv-python-headless
uv pip install --python $Py @UvArgs --no-deps mediapipe==1.3.0
uv pip install --python $Py @UvArgs -e (Join-Path $Vendor "Hunyuan3D-2")

# ------------------------------------------------- extensiones CUDA (C++)
Step "Compilando rasterizador y renderer de texturas (tarda varios minutos)"
$tex = Join-Path $Vendor "Hunyuan3D-2\hy3dgen\texgen"
$cmd = "call `"$vcvars`" && set DISTUTILS_USE_SDK=1 && " +
       "cd /d `"$tex\custom_rasterizer`" && `"$Py`" -m pip install --no-build-isolation $PipArgs . && " +
       "cd /d `"$tex\differentiable_renderer`" && `"$Py`" -m pip install --no-build-isolation $PipArgs ."
& uv pip install --python $Py @UvArgs pip setuptools wheel
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { Fail "Falló la compilación de las extensiones de textura. Revisa CUDA 12.4 y VS Build Tools." }

if (-not $SkipSF3D) {
    Step "Stable Fast 3D (extensiones)"
    $sf = Join-Path $Vendor "stable-fast-3d"
    Install-Reqs (Join-Path $sf "requirements.txt")
    $cmd = "call `"$vcvars`" && set DISTUTILS_USE_SDK=1 && cd /d `"$sf`" && " +
           "`"$Py`" -m pip install --no-build-isolation $PipArgs ./texture_baker ./uv_unwrapper"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "AVISO: SF3D no compiló; el resto sigue funcionando." -ForegroundColor Yellow }
}

# ---------------------------------------------------------------- pesos
# Carpeta de modelos elegida en la app (Requisitos) o <app>\models
$Models = if ($env:CRONO3D_MODELS) { $env:CRONO3D_MODELS } else { Join-Path $Root "models" }
$env:HF_HOME = Join-Path $Models "hf"
if ($DownloadWeights -and -not $Offline) {
    Step "Descargando pesos (decenas de GB)"
    & $Py -c "from huggingface_hub import snapshot_download as d; d('tencent/Hunyuan3D-2.1', allow_patterns=['hunyuan3d-dit-v2-1/*']); d('tencent/Hunyuan3D-2', allow_patterns=['hunyuan3d-paint-v2-0-turbo/*','hunyuan3d-delight-v2-0/*','hunyuan3d-paint-v2-0/*']); d('tencent/Hunyuan3D-2mini', allow_patterns=['hunyuan3d-dit-v2-mini/*']); d('stabilityai/sdxl-turbo', allow_patterns=['*.json','*.txt','*fp16.safetensors'])"
}

Step "Prueba rápida"
& $Py -c "import json,server.gpu as g; i=g.gpu_info(); print(i); assert i.get('cuda'); open(r'.venv\crono3d_gpu.json','w').write(json.dumps(i))"
if ($LASTEXITCODE -ne 0) { Fail "La prueba de GPU falló." }
Write-Host "`nListo. Motor de IA instalado." -ForegroundColor Green
if (-not $SkipSF3D) {
    Write-Host "Para Stable Fast 3D: acepta la licencia en https://huggingface.co/stabilityai/stable-fast-3d y ejecuta:" -ForegroundColor Yellow
    Write-Host "  .venv\Scripts\huggingface-cli.exe login"
}
