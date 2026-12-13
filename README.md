# pipRAG

Proyecto de aprendizaje para construir una API con FastAPI que permita subir un PDF,
hacer preguntas sobre su contenido y recibir respuestas con citas a las páginas fuente.

## Alcance inicial

El primer flujo que se diseñará es:

1. Recibir un PDF.
2. Extraer su texto conservando el número de página.
3. Dividir el texto en fragmentos recuperables ligados a su página.
4. Recuperar el contexto relevante para una pregunta.
5. Generar una respuesta que indique sus fuentes.

La selección del proveedor de modelos y del almacén de vectores queda pendiente hasta
diseñar y validar el flujo básico.

## Configuración local

Requiere Python 3.11 o posterior. Crea y activa un entorno virtual, instala el proyecto
con sus dependencias de desarrollo y ejecuta las herramientas definidas en `pyproject.toml`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

La aplicación y las pruebas todavía no están implementadas; este repositorio contiene
únicamente la configuración inicial del proyecto.
