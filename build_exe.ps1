# Compila "CRONO MODELADO 3D.exe" en dist\CRONO MODELADO 3D\
# Uso: powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Py = ".venv\Scripts\python.exe"
$Name = "CRONO MODELADO 3D"
$Dist = "dist\$Name"

uv pip install --python $Py -r requirements.txt pyinstaller

# Carpetas pesadas (modelos, Blender, entornos de IA) que viven en la raíz del proyecto.
# En dist\ se enlazan con uniones de directorio, sin copiar gigas. Se quitan antes de
# compilar (rmdir sólo borra el enlace, nunca el contenido) para que PyInstaller no las toque.
$Linked = "models", "tools", "vendor", ".venv_cpu", ".venv_unirig"
foreach ($d in $Linked) {
    $link = Join-Path $Dist $d
    if (Test-Path $link) {
        if ((Get-Item $link -Force).LinkType -eq "Junction") { cmd /c rmdir "$link" | Out-Null }
        else { throw "$link no es un enlace: muévelo antes de compilar" }
    }
}

# La app no puede estar abierta: PyInstaller vacía la carpeta del exe.
$exe = Join-Path (Resolve-Path ".") "$Dist\$Name.exe"
if (Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) {
    throw "Cierra CRONO MODELADO 3D antes de compilar."
}
# Historial de trabajos y ajustes del usuario (data\): se aparta y se devuelve al final.
$Keep = "dist\_keep_data"
$UserData = Join-Path $Dist "data"
if (Test-Path $UserData) {
    if (Test-Path $Keep) { throw "Ya existe $Keep de una compilación anterior: devuélvelo a $UserData antes de seguir." }
    try { Move-Item $UserData $Keep -ErrorAction Stop }
    catch { throw "No puedo apartar $UserData (¿el servidor de la app sigue abierto?). Ciérralo y vuelve a compilar." }
}

& $Py -m PyInstaller --noconfirm --clean --windowed --onedir `
    --name $Name `
    --icon app\icon.ico `
    --add-data "app\icon.png;app" `
    --add-data "app\icon.ico;app" `
    --hidden-import server.main `
    --collect-submodules server `
    --collect-submodules uvicorn `
    --collect-data trimesh `
    --hidden-import app.mcp_server `
    --hidden-import app.claude_connect `
    --hidden-import app.viewer_host `
    --collect-submodules mcp.server `
    --exclude-module tkinter `
    --exclude-module matplotlib `
    --exclude-module torch `
    --exclude-module pytest `
    run_app.py
if ($LASTEXITCODE -ne 0) {
    if (Test-Path $Keep) { New-Item -ItemType Directory -Force $Dist | Out-Null; Move-Item $Keep $UserData }
    throw "PyInstaller falló"
}
if (Test-Path $Keep) { Move-Item $Keep $UserData }

# Archivos que van junto al exe: el visor, el código del servidor (lo usa el
# motor de IA cuando se instala) y los scripts de instalación.
Copy-Item -Recurse -Force viewer "$Dist\viewer"
New-Item -ItemType Directory -Force "$Dist\server" | Out-Null
robocopy server "$Dist\server" /E /XD __pycache__ /NFL /NDL /NJH /NJS | Out-Null
robocopy third_party "$Dist\third_party" /E /XD __pycache__ /NFL /NDL /NJH /NJS | Out-Null
foreach ($f in "setup_gpu.ps1", "setup_unirig.ps1", "setup_cpu.ps1", "make_offline_pack.ps1", "install_local.ps1", "install_base.ps1", "requirements-server.txt", "README.md") { Copy-Item -Force $f $Dist }
foreach ($d in $Linked) {
    if (Test-Path $d) { New-Item -ItemType Junction -Path (Join-Path $Dist $d) -Target (Resolve-Path $d) | Out-Null }
}
Write-Host "Listo: $Dist\$Name.exe" -ForegroundColor Green

