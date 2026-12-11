# Instala el motor de IA para PCs SIN GPU NVIDIA (CPU): TripoSR + SD-Turbo.
#
# Va en su propio entorno (.venv_cpu, Python 3.11 + PyTorch para CPU) y no toca .venv\.
# Los pesos de los modelos se descargan aparte desde Requisitos (TripoSR, SD-Turbo, U²-Net).
# Uso: powershell -ExecutionPolicy Bypass -File .\setup_cpu.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv_cpu"
$Py = Join-Path $Venv "Scripts\python.exe"
$Repo = Join-Path $Root "vendor\TripoSR"

function Step($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }
function Fail($t) { Write-Host "ERROR: $t" -ForegroundColor Red; exit 1 }

Step "Verificando requisitos"
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "Falta Git: https://git-scm.com/download/win" }
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Step "Descargando TripoSR (código, licencia MIT)"
New-Item -ItemType Directory -Force (Join-Path $Root "vendor") | Out-Null
if (Test-Path $Repo) { Write-Host "TripoSR ya existe" } else { git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git $Repo }

Step "Entorno Python 3.11"
if (-not (Test-Path $Py)) { uv venv $Venv --python 3.11 }

Step "PyTorch para CPU"
uv pip install --python $Py torch --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { Fail "No se pudo instalar PyTorch." }

Step "Servidor y dependencias de los modelos"
# torchmcubes (extensión compilada) se sustituye por scikit-image: no hace falta compilador.
uv pip install --python $Py -r (Join-Path $Root "requirements-server.txt") omegaconf==2.3.0 einops==0.7.0 `
    transformers==4.44.2 "huggingface_hub<0.26" "rembg[cpu]" xatlas==0.0.9 moderngl==5.10.0 scikit-image `
    diffusers==0.31.0 accelerate "numpy<2"
if ($LASTEXITCODE -ne 0) { Fail "No se pudieron instalar las dependencias." }
# Animación desde video: MediaPipe sin sus dependencias (traería opencv-contrib, que choca con el headless).
uv pip install --python $Py absl-py flatbuffers matplotlib opencv-python-headless sounddevice psd-tools
uv pip install --python $Py --no-deps mediapipe==1.3.0

Step "Prueba rápida"
& $Py -c "import torch, omegaconf, einops, transformers, skimage, xatlas, diffusers, rembg, fastapi; print('ok torch', torch.__version__)"
if ($LASTEXITCODE -ne 0) { Fail "El entorno no importa sus librerías; revisa los mensajes de arriba." }
& $Py -c "import json; open(r'$Venv\crono3d_cpu.json','w').write(json.dumps({'torch': 'cpu'}))"
Write-Host "`nListo. Motor CPU instalado. Descarga TripoSR (y SD-Turbo para texto) en Requisitos." -ForegroundColor Green
