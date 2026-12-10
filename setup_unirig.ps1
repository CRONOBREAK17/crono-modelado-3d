# Instala UniRig (rig automático con IA para cualquier forma) en su propio entorno.
#
# UniRig necesita Python 3.11 (por bpy) y librerías distintas al motor principal,
# así que va en .venv_unirig\ y no toca .venv\.
# Requisitos: driver NVIDIA, Git para Windows (trae bash) y ~8 GB libres.
# Uso: powershell -ExecutionPolicy Bypass -File .\setup_unirig.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv_unirig"
$Py = Join-Path $Venv "Scripts\python.exe"
$Repo = Join-Path $Root "vendor\UniRig"
# Sin internet: offline\wheels\unirig (copia hecha a mano)
$Off = Join-Path $Root "offline"
$W = Join-Path $Off "wheels\unirig"
$Offline = Test-Path $W
$UvArgs = if ($Offline) { @("--offline", "--no-index", "--find-links", $W) } else { @() }
if ($Offline) { $env:Path = "$Off\bin;$env:Path"; Write-Host "Instalando SIN INTERNET desde $Off" -ForegroundColor Cyan }

function Step($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }
function Fail($t) { Write-Host "ERROR: $t" -ForegroundColor Red; exit 1 }

Step "Verificando requisitos"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "No encuentro nvidia-smi. Instala el driver NVIDIA." }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "Falta Git: https://git-scm.com/download/win" }
$bash = Join-Path (Split-Path (Split-Path (Get-Command git).Source)) "bin\bash.exe"
if (-not (Test-Path $bash)) { Fail "No encuentro bash.exe de Git para Windows ($bash)." }
Write-Host "bash: $bash"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Step "Descargando UniRig"
New-Item -ItemType Directory -Force (Join-Path $Root "vendor") | Out-Null
if (Test-Path $Repo) { Write-Host "UniRig ya existe" }
elseif ($Offline) { Fail "El paquete no trae vendor\UniRig: créalo con UniRig incluido." }
else { git clone --depth 1 https://github.com/VAST-AI-Research/UniRig.git $Repo }

Step "Entorno Python 3.11"
$PyBase = if ($Offline) { Join-Path $Off "python\cpython-3.11\python.exe" } else { "3.11" }
if (-not (Test-Path $Py)) { uv venv $Venv --python $PyBase }
uv pip install --python $Py @UvArgs pip setuptools wheel

Step "PyTorch 2.5.1 + CUDA 12.4"
if ($Offline) { uv pip install --python $Py @UvArgs torch==2.5.1+cu124 torchvision==0.20.1+cu124 }
else { uv pip install --python $Py torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 }
& $Py -c "import torch;assert torch.cuda.is_available();print('torch',torch.__version__,torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { Fail "PyTorch no ve la GPU." }

Step "Dependencias de UniRig"
$tmp = Join-Path $env:TEMP ("crono3d_unirig_" + [guid]::NewGuid() + ".txt")
Get-Content (Join-Path $Repo "requirements.txt") |
    Where-Object { $_ -notmatch '^\s*(torch|torchvision|torchaudio|flash[-_]attn|spconv)\b' -and $_.Trim() -ne "" } |
    Set-Content -Encoding ascii $tmp
uv pip install --python $Py @UvArgs -r $tmp
Remove-Item $tmp
$ok = $false
foreach ($sp in "spconv-cu124", "spconv-cu121", "spconv-cu120") {
    uv pip install --python $Py @UvArgs $sp
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
}
if (-not $ok) { Fail "No se pudo instalar spconv." }
if ($Offline) { uv pip install --python $Py @UvArgs torch_scatter torch_cluster }
else { uv pip install --python $Py torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.5.0+cu124.html }
uv pip install --python $Py @UvArgs numpy==1.26.4 huggingface_hub

Step "Ajustes para Windows"
# flash-attn no tiene instalador oficial para Windows: se usa la atención nativa de PyTorch (sdpa).
Get-ChildItem $Repo -Recurse -Include *.py, *.yaml |
    Where-Object { (Get-Content $_.FullName -Raw) -match 'flash_attention_2' } |
    ForEach-Object {
        $t = (Get-Content $_.FullName -Raw) -replace 'flash_attention_2', 'sdpa'
        [IO.File]::WriteAllText($_.FullName, $t)
        Write-Host "sdpa en $($_.Name)"
    }

Step "Prueba rápida"
# Carpeta de modelos elegida en la app (Requisitos) o <app>\models
$Models = if ($env:CRONO3D_MODELS) { $env:CRONO3D_MODELS } else { Join-Path $Root "models" }
$env:HF_HOME = Join-Path $Models "hf"
Push-Location $Repo
& $Py -c "import torch, spconv, torch_scatter, torch_cluster, bpy; print('ok', bpy.app.version_string)"
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Fail "UniRig no importa sus librerías; revisa los mensajes de arriba." }
& $Py -c "import json; open(r'$Venv\crono3d_unirig.json','w').write(json.dumps({'bash': r'$bash'}))"
Write-Host "`nListo. UniRig instalado." -ForegroundColor Green
