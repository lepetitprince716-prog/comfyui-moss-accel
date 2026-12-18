__all__ = ["comfy_entrypoint"]


async def comfy_entrypoint():
    from .node import MOSSImageAccelerateExtension

    return MOSSImageAccelerateExtension()
