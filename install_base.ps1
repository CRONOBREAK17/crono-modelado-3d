# Instala desde internet los programas que el motor de IA necesita (no los modelos):
#   git   Git
#   vs    Visual Studio 2022 Build Tools con C++ (para compilar las extensiones de textura)
#   cuda  CUDA Toolkit 12.6 (la 12.4 no acepta el MSVC 14.4x de las Build Tools 2022 actuales)
# Usa winget (viene con Windows 10/11). Windows puede pedir permiso de administrador en cada uno.
# Salta lo que ya está instalado. La app lo lanza desde Requisitos -> «Instalar lo básico».
#
# Uso: powershell -ExecutionPolicy Bypass -File .\install_base.ps1 -Items git,vs,cuda
param([string[]]$Items = @("git", "vs", "cuda"))
$ErrorActionPreference = "Stop"
$Items = @($Items | ForEach-Object { $_ -split "," } | Where-Object { $_ })

function Step($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }
function Fail($t) { Write-Host "ERROR: $t" -ForegroundColor Red; exit 1 }
function Refresh-Path {
    $m = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $u = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$m;$u;$env:Path"
    $cp = [Environment]::GetEnvironmentVariable("CUDA_PATH", "Machine")
    if ($cp) { $env:CUDA_PATH = $cp }
}
function Has-Git { Refresh-Path; [bool](Get-Command git -ErrorAction SilentlyContinue) }
function Has-VS {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return $false }
    [bool](& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
}
function Has-Cuda {
    Refresh-Path
    if (Get-Command nvcc -ErrorAction SilentlyContinue) { return $true }
    [bool](Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*\bin\nvcc.exe" -ErrorAction SilentlyContinue)
}
# Sólo lo necesario para compilar (sin el driver de pantalla: no se toca el driver que ya tiene la PC).
$CudaParts = "nvcc cudart cublas cublas_dev cufft cufft_dev curand curand_dev cusolver cusolver_dev cusparse " +
             "cusparse_dev nvrtc nvrtc_dev nvtx nvjitlink thrust cupti cuda_profiler_api visual_studio_integration"
$CudaArgs = "-s " + (($CudaParts -split " " | ForEach-Object { "${_}_12.6" }) -join " ")
function Winget-Install([string]$id, [string[]]$extra) {
    $wa = @("install", "--id", $id, "-e", "--accept-package-agreements", "--accept-source-agreements",
              "--disable-interactivity") + $extra
    Write-Host "winget $($wa -join ' ')"
    & winget @wa | Out-Host  # Out-Host: la salida de winget no debe volverse el resultado de la función
    # 0 = instalado; -1978335189 = ya estaba instalado y no hay versión nueva.
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne -1978335189) { return $false }
    return $true
}

Step "Revisando qué falta"
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Fail "No encuentro winget (Instalador de aplicación de Microsoft). Actualízalo desde Microsoft Store o instala los programas a mano."
}
Write-Host "Pedido: $($Items -join ', ')"

if ($Items -contains "git") {
    Step "Git"
    if (Has-Git) { Write-Host "Ya está instalado." }
    elseif (-not (Winget-Install "Git.Git" @("--silent")) -or -not (Has-Git)) { Fail "No se pudo instalar Git." }
    else { Write-Host "Git instalado." }
}

if ($Items -contains "vs") {
    Step "Visual Studio Build Tools (C++)"
    if (Has-VS) { Write-Host "Ya está instalado." }
    else {
        Write-Host "Descarga ~2-3 GB; puede tardar 10-20 minutos."
        $ok = Winget-Install "Microsoft.VisualStudio.2022.BuildTools" @("--override",
            "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended")
        if (-not $ok -or -not (Has-VS)) { Fail "No se pudieron instalar las herramientas C++ de Visual Studio." }
        Write-Host "Herramientas C++ instaladas."
    }
}

if ($Items -contains "cuda") {
    Step "CUDA Toolkit 12.6"
    if (Has-Cuda) { Write-Host "Ya está instalado." }
    else {
        Write-Host "Descarga ~3 GB; puede tardar 10-20 minutos. No cambia el driver de la tarjeta."
        $ok = Winget-Install "Nvidia.CUDA" @("--version", "12.6", "--override", $CudaArgs)
        if (-not $ok -or -not (Has-Cuda)) { Fail "No se pudo instalar CUDA 12.6." }
        Write-Host "CUDA 12.6 instalado."
    }
}

Write-Host "`nListo: programas base instalados." -ForegroundColor Green
