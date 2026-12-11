# Compila "CRONO MODELADO 3D.exe" en dist\CRONO MODELADO 3D\
# Uso: powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Py = ".venv\Scripts\python.exe"
$Name = "CRONO MODELADO 3D"
$Dist = "dist\$Name"

uv pip install --python $Py -r requirements.txt pyinstaller

# La app no puede estar abierta: PyInstaller vacía la carpeta del exe.
$exe = Join-Path (Resolve-Path ".") "$Dist\$Name.exe"
if (Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) {
    throw "Cierra CRONO MODELADO 3D (y los procesos «crono3d» de Claude) antes de compilar."
}

# Carpetas pesadas junto al exe: modelos, Blender, entornos de IA instalados desde la app (.venv,
# .venv_unirig…) y el código de los modelos (vendor). PyInstaller vacía la carpeta del exe, así que
# antes de compilar los enlaces se quitan (rmdir sólo borra el enlace) y las carpetas reales se
# apartan a dist\_keep (mismo disco: es instantáneo); al final vuelven a su sitio.
$Linked = "models", "tools", "vendor", ".venv_cpu", ".venv_unirig"
$Heavy = @($Linked) + ".venv", "data"
$Keep = "dist\_keep"
if (Test-Path $Keep) { throw "Ya existe $Keep de una compilación anterior: devuelve su contenido a $Dist antes de seguir." }
foreach ($d in $Heavy) {
    $item = Join-Path $Dist $d
    if (-not (Test-Path $item)) { continue }
    if ((Get-Item $item -Force).LinkType -eq "Junction") { cmd /c rmdir "$item" | Out-Null; continue }
    New-Item -ItemType Directory -Force $Keep | Out-Null
    try { Move-Item $item (Join-Path $Keep $d) -ErrorAction Stop }
    catch { throw "No puedo apartar $item (¿la app o una instalación sigue abierta?). Ciérrala y vuelve a compilar." }
}
function Restore-Kept {
    if (-not (Test-Path $Keep)) { return }
    New-Item -ItemType Directory -Force $Dist | Out-Null
    Get-ChildItem $Keep -Force | ForEach-Object { Move-Item $_.FullName (Join-Path $Dist $_.Name) }
    Remove-Item $Keep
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
foreach ($f in "setup_gpu.ps1", "setup_unirig.ps1", "setup_cpu.ps1", "install_base.ps1", "requirements-server.txt", "README.md") { Copy-Item -Force $f $Dist }
foreach ($d in $Linked) {
    if (Test-Path $d) { New-Item -ItemType Junction -Path (Join-Path $Dist $d) -Target (Resolve-Path $d) | Out-Null }
}
Write-Host "Listo: $Dist\$Name.exe" -ForegroundColor Green

