# Instala CRONO MODELADO 3D en el disco de esta PC copiándolo desde donde corre ahora (p. ej. la USB),
# sin los modelos de IA. No usa internet.
#
# Copia la app, Blender (tools\), el código de los modelos (vendor\), el Python portátil y los entornos
# ya instalados (.venv, .venv_cpu, .venv_unirig). Los entornos guardan rutas absolutas: se corrigen
# para la carpeta nueva, así no hay que volver a instalar ni compilar nada. No copia los modelos, el
# historial de trabajos, ni los .whl / instaladores del paquete. La app nueva sigue buscando los modelos
# en -ModelsDir (puedes cambiar la carpeta después en Requisitos).
#
# Uso: powershell -ExecutionPolicy Bypass -File .\install_local.ps1 -Dest "C:\CRONO MODELADO 3D" [-ModelsDir E:\Models] [-NoShortcuts]
param(
    [Parameter(Mandatory = $true)][string]$Dest,
    [string]$ModelsDir,
    [switch]$NoShortcuts
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path $PSScriptRoot).Path.TrimEnd('\')
$Dest = [IO.Path]::GetFullPath($Dest).TrimEnd('\')

function Step($t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }
function Fail($t) { Write-Host "ERROR: $t" -ForegroundColor Red; exit 1 }

Step "Revisando"
if ($Dest -ieq $Root) { Fail "La app ya está en $Dest." }
if ($Dest.StartsWith($Root + '\', [StringComparison]::OrdinalIgnoreCase)) { Fail "El destino no puede estar dentro de la carpeta de la app." }
$exe = Join-Path $Root "CRONO MODELADO 3D.exe"
$running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -ieq (Join-Path $Dest "CRONO MODELADO 3D.exe") }
if ($running) { Fail "La copia de $Dest está abierta: ciérrala y vuelve a intentar." }
Write-Host "Desde: $Root"
Write-Host "Hacia: $Dest"
try {
    $free = (Get-PSDrive $Dest.Substring(0, 1)).Free
    Write-Host ("Libre en el destino: {0:N1} GB" -f ($free / 1GB))
} catch { }

Step "Copiando la app, Blender y los entornos (sin modelos)"
# /XD con ruta completa sólo excluye esa carpeta (con un nombre suelto excluiría cualquiera que se llame igual).
$skip = @("$Root\models", "$Root\data", "$Root\offline\wheels", "$Root\offline\installers", "$Root\dist",
          "$Root\build", "$Root\.git", "__pycache__", ".pytest_cache")
if ($ModelsDir) { $skip += [IO.Path]::GetFullPath($ModelsDir).TrimEnd('\') }
robocopy $Root $Dest /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1 /XD @skip /XF *.pyc *.part running.flag | Out-Null
if ($LASTEXITCODE -ge 8) { Fail "No se pudo copiar (robocopy $LASTEXITCODE). ¿Hay espacio en el disco?" }
$global:LASTEXITCODE = 0

Step "Ajustando los entornos de Python a la carpeta nueva"
$utf8 = New-Object Text.UTF8Encoding $false
$pairs = @(
    @($Root.Replace('\', '\\'), $Dest.Replace('\', '\\')),  # dentro de código Python (finders editables)
    @($Root, $Dest),
    @($Root.Replace('\', '/'), $Dest.Replace('\', '/')),
    @(([Uri]::EscapeUriString($Root.Replace('\', '/'))), ([Uri]::EscapeUriString($Dest.Replace('\', '/'))))
)
foreach ($venv in ".venv", ".venv_cpu", ".venv_unirig") {
    $v = Join-Path $Dest $venv
    if (-not (Test-Path (Join-Path $v "pyvenv.cfg"))) { continue }
    $files = @(Get-Item (Join-Path $v "pyvenv.cfg"))
    $site = Join-Path $v "Lib\site-packages"
    if (Test-Path $site) {
        $files += Get-ChildItem $site -File -Include *.pth, *.egg-link, "__editable__*.py" -Recurse -Depth 0 -ErrorAction SilentlyContinue
        $files += Get-ChildItem $site -Directory -Filter *.dist-info -ErrorAction SilentlyContinue |
            ForEach-Object { Get-ChildItem $_.FullName -File -Filter direct_url.json -ErrorAction SilentlyContinue }
    }
    $files += Get-ChildItem (Join-Path $v "Scripts\*") -File -Include activate*, *.bat -ErrorAction SilentlyContinue
    $n = 0
    foreach ($f in $files) {
        $t = [IO.File]::ReadAllText($f.FullName)
        $new = $t
        foreach ($p in $pairs) { $new = [regex]::Replace($new, [regex]::Escape($p[0]), $p[1].Replace('$', '$$'), "IgnoreCase") }
        if ($new -ne $t) { [IO.File]::WriteAllText($f.FullName, $new, $utf8); $n++ }
    }
    $py = Join-Path $v "Scripts\python.exe"
    $out = & $py -c "import sys; print(sys.prefix)" 2>&1
    if ($LASTEXITCODE -ne 0) { Fail "El entorno $venv no arranca en la carpeta nueva: $out" }
    Write-Host "$venv listo ($n archivos ajustados) -> $out"
}

Step "Configuración"
$cfg = @{}
$sf = Join-Path $Root "data\settings.json"
if (Test-Path $sf) { (Get-Content $sf -Raw -Encoding UTF8 | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $cfg[$_.Name] = $_.Value } }
if ($ModelsDir) {
    $cfg["models_dir"] = [IO.Path]::GetFullPath($ModelsDir)
    Write-Host "Los modelos se siguen buscando en $($cfg['models_dir'])"
}
New-Item -ItemType Directory -Force (Join-Path $Dest "data") | Out-Null
[IO.File]::WriteAllText((Join-Path $Dest "data\settings.json"), ($cfg | ConvertTo-Json), $utf8)

if (-not $NoShortcuts) {
    Step "Accesos directos"
    $target = Join-Path $Dest "CRONO MODELADO 3D.exe"
    if (-not (Test-Path $target)) { $target = Join-Path $Dest "Iniciar CRONO 3D.bat" }
    $sh = New-Object -ComObject WScript.Shell
    $places = @([Environment]::GetFolderPath("Desktop"), (Join-Path ([Environment]::GetFolderPath("Programs")) ""))
    foreach ($dir in $places) {
        if (-not $dir -or -not (Test-Path $dir)) { continue }
        $lnk = $sh.CreateShortcut((Join-Path $dir "CRONO MODELADO 3D.lnk"))
        $lnk.TargetPath = $target
        $lnk.WorkingDirectory = $Dest
        if ($target -like "*.exe") { $lnk.IconLocation = "$target,0" }
        $lnk.Save()
        Write-Host "Acceso directo: $dir"
    }
}

$gb = [math]::Round(((Get-ChildItem $Dest -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum) / 1GB, 1)
Write-Host "`nListo: CRONO MODELADO 3D instalado en $Dest ($gb GB). Ábrelo desde el acceso directo del Escritorio." -ForegroundColor Green
