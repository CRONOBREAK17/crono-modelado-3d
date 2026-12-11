# Instalación de los modelos de IA en la PC con NVIDIA (RTX 3060 12 GB).
#
# Requisitos previos (instálalos a mano antes):
#   1. Driver NVIDIA reciente.
#   2. CUDA Toolkit 12.6  -> https://developer.nvidia.com/cuda-12-6-3-download-archive
#      (la 12.4 no acepta el compilador MSVC 14.4x de las Build Tools 2022 actuales)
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
# Si existe offline\wheels\gpu (copia hecha a mano) se instala todo desde ahí, sin internet.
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
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "No encuentro nvidia-smi. Instala el driver NVIDIA." }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if (-not $Offline -and -not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "Falta Git: https://git-scm.com/download/win" }
# nvcc: del PATH, de CUDA_PATH o de la carpeta por defecto (recién instalado puede no estar aún en el PATH).
$nvccExe = (Get-Command nvcc -ErrorAction SilentlyContinue).Source
if (-not $nvccExe -and $env:CUDA_PATH -and (Test-Path "$env:CUDA_PATH\bin\nvcc.exe")) { $nvccExe = "$env:CUDA_PATH\bin\nvcc.exe" }
if (-not $nvccExe) {
    $nvccExe = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvcc.exe" -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.Directory.Parent.Name.TrimStart("v")) } | Select-Object -Last 1 -ExpandProperty FullName
}
if (-not $nvccExe) { Fail "Falta CUDA Toolkit (nvcc). En Requisitos pulsa «Verificar CUDA» o «Instalar lo básico» (instala CUDA 12.6)." }
$cudaHome = Split-Path (Split-Path $nvccExe)
$env:CUDA_PATH = $cudaHome; $env:CUDA_HOME = $cudaHome
$env:Path = "$cudaHome\bin;$env:Path"
$cudaVer = [regex]::Match((& $nvccExe --version | Out-String), "release ([\d.]+)").Groups[1].Value
Write-Host "CUDA $cudaVer en $cudaHome"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { $null }
if (-not $vsPath) { Fail "Faltan las herramientas C++ de Visual Studio (Build Tools 2022, 'Desarrollo de escritorio con C++')." }
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
# CUDA rechaza los MSVC más nuevos que conoce (12.4: hasta 14.39; 12.5-12.9: hasta 14.4x). Si Visual
# Studio trae varios, se compila con el más nuevo que esta CUDA acepta (-vcvars_ver).
$maxMinor = if ($cudaVer -and [version]$cudaVer -le [version]"12.4") { 39 } else { 49 }
$tools = @(Get-ChildItem (Join-Path $vsPath "VC\Tools\MSVC") -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^14\.\d+\.\d+$' } | Sort-Object { [version]$_.Name })
$fit = $tools | Where-Object { [int]($_.Name.Split(".")[1]) -le $maxMinor } | Select-Object -Last 1
$vcvarsArgs = ""
if ($fit) {
    $vcvarsArgs = "-vcvars_ver=" + ($fit.Name.Split(".")[0..1] -join ".")
    Write-Host "Compilador MSVC $($fit.Name) (compatible con CUDA $cudaVer)"
} else {
    Write-Host "AVISO: ningún MSVC instalado ($(($tools | ForEach-Object Name) -join ', ')) es compatible con CUDA $cudaVer; se intenta con -allow-unsupported-compiler." -ForegroundColor Yellow
    $env:NVCC_APPEND_FLAGS = "-allow-unsupported-compiler"
}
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
# Versiones fijas: las últimas (diffusers 0.36+, transformers 5, hub 1.x) piden PyTorch 2.6+ (torch.accelerator).
uv pip install --python $Py @UvArgs "diffusers==0.34.0" "transformers==4.46.3" "accelerate==1.1.1" "peft==0.15.2" "huggingface_hub==0.34.4" "rembg[gpu]" onnxruntime-gpu pybind11 ninja spandrel einops jaxtyping typeguard omegaconf scikit-image
# Animación desde video: MediaPipe sin sus dependencias (traería opencv-contrib, que choca con el headless).
uv pip install --python $Py @UvArgs absl-py flatbuffers matplotlib opencv-python-headless sounddevice psd-tools
uv pip install --python $Py @UvArgs --no-deps mediapipe==1.3.0
uv pip install --python $Py @UvArgs -e (Join-Path $Vendor "Hunyuan3D-2")

# ------------------------------------------------- extensiones CUDA (C++)
Step "Compilando rasterizador y renderer de texturas (tarda varios minutos)"
# ninja/nvcc fallan con letras como la Ñ en la ruta («missing and no known rule to make it»): si la
# carpeta de la app no es ASCII, se compila a través de una unión de directorio con ruta ASCII.
$BRoot = $Root
if ($Root -match '[^\x20-\x7E]') {
    $BRoot = Join-Path $env:SystemDrive "crono3d_build"
    if (Test-Path $BRoot) {
        if ((Get-Item $BRoot -Force).LinkType -eq "Junction") { cmd /c rmdir "$BRoot" | Out-Null }
        else { Fail "$BRoot existe y no es un enlace: bórralo o renómbralo y vuelve a intentar." }
    }
    New-Item -ItemType Junction -Path $BRoot -Target $Root | Out-Null
    Write-Host "Ruta con acentos o Ñ: compilo a través de $BRoot"
}
$BPy = Join-Path $BRoot ".venv\Scripts\python.exe"
$BVendor = Join-Path $BRoot "vendor"
$BPipArgs = if ($Offline) { "--no-index --find-links `"$(Join-Path $BRoot 'offline\wheels\gpu')`"" } else { "" }
$tex = Join-Path $BVendor "Hunyuan3D-2\hy3dgen\texgen"
$cmd = "call `"$vcvars`" $vcvarsArgs && set DISTUTILS_USE_SDK=1 && " +
       "cd /d `"$tex\custom_rasterizer`" && `"$BPy`" -m pip install --no-build-isolation $BPipArgs . && " +
       "cd /d `"$tex\differentiable_renderer`" && `"$BPy`" -m pip install --no-build-isolation $BPipArgs ."
& uv pip install --python $Py @UvArgs pip setuptools wheel
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { Fail "Falló la compilación de las extensiones de textura. Pulsa «Verificar CUDA» en Requisitos." }

if (-not $SkipSF3D) {
    Step "Stable Fast 3D (extensiones)"
    $sf = Join-Path $Vendor "stable-fast-3d"
    Install-Reqs (Join-Path $sf "requirements.txt")
    $cmd = "call `"$vcvars`" $vcvarsArgs && set DISTUTILS_USE_SDK=1 && cd /d `"$(Join-Path $BVendor 'stable-fast-3d')`" && " +
           "`"$BPy`" -m pip install --no-build-isolation $BPipArgs ./texture_baker ./uv_unwrapper"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "AVISO: SF3D no compiló; el resto sigue funcionando." -ForegroundColor Yellow }
}
if ($BRoot -ne $Root) { cmd /c rmdir "$BRoot" | Out-Null }  # sólo quita el enlace, no los archivos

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
