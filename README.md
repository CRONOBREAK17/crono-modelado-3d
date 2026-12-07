# CRONO MODELADO 3D

App de escritorio local (Windows) para generar modelos 3D con IA, al estilo de Meshy, Tripo o Hyper3D, sin nube.

| Función | Motor real (GPU) | Modo simulado (sin GPU) |
|---|---|---|
| Imagen → 3D | Hunyuan3D 2.1 (forma, ~10 GB), Hunyuan3D 2 mini, Stable Fast 3D | Relieve desde la silueta |
| Texto → 3D | SDXL-Turbo → imagen → Hunyuan3D | Primitiva según palabras clave |
| Textura PBR | Hunyuan3D 2 paint con descarga a RAM | Proyección frontal |
| Remesh | Reducción de triángulos (CPU) o quads con QuadriFlow (Blender) | Igual |
| Rig | Esqueleto humanoide con nombres del maniquí de UE5 + pesos automáticos (Blender) | Igual |
| Exportar | GLB, OBJ, FBX (ajustes para UE5 o Blender) | Igual |

## Estructura

```
app/        UI PySide6 (habla con el servidor por HTTP)
server/     FastAPI + cola de un solo worker (un modelo en VRAM a la vez)
  pipelines/      trabajos: import, image_to_3d, text_to_3d, texture, remesh, rig, export
  blender_scripts/  scripts que corren en Blender sin ventana
viewer/     visor three.js (servido por el servidor en /viewer/)
vendor/     repos de los modelos (lo crea setup_gpu.ps1)
models/     pesos de Hugging Face (HF_HOME apunta aquí)
data/jobs/  resultados de cada trabajo
```

## Instalar en la PC con la RTX 3060

1. Copia esta carpeta. No hace falta copiar `.venv`, `data` ni `models`.
2. Instala a mano: driver NVIDIA, CUDA Toolkit 12.4, Visual Studio 2022 Build Tools ("Desarrollo de escritorio con C++"), Git y Blender 4.2+.
3. En PowerShell, dentro de la carpeta:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1 -DownloadWeights
```

4. Abre `Iniciar CRONO 3D.bat`.

Sin GPU (sólo para probar la interfaz): `instalar.ps1` y luego `Iniciar CRONO 3D.bat`.

## Variables de entorno

| Variable | Valor por defecto | Uso |
|---|---|---|
| `CRONO3D_BACKEND` | `auto` | `mock` fuerza modo simulado, `gpu` exige CUDA |
| `CRONO3D_HOST` / `CRONO3D_PORT` | `127.0.0.1` / `8765` | Pon `0.0.0.0` para usar la UI desde otra PC de la red |
| `CRONO3D_BLENDER` | detección automática | Ruta a `blender.exe` |
| `CRONO3D_LOW_VRAM` | `1` | Descarga a RAM en el texturizado |

## Pruebas

```powershell
.venv\Scripts\python.exe -m pytest -q tests
```

## Licencias de los modelos

Hunyuan3D (Tencent Hunyuan Community License) no permite su uso en la UE, Reino Unido ni Corea del Sur, y pide licencia aparte por encima de 1 millón de usuarios activos mensuales. Stable Fast 3D usa la Stability AI Community License (gratis por debajo de 1 millón de USD de ingresos anuales). Revisa cada licencia antes de vender assets.
