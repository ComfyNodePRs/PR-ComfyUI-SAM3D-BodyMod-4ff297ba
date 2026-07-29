from .nodes import SAM3DBodyModExtension


WEB_DIRECTORY = "./web"


async def comfy_entrypoint() -> SAM3DBodyModExtension:
    return SAM3DBodyModExtension()


__all__ = ["WEB_DIRECTORY", "comfy_entrypoint"]
