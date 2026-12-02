"""Descriptor and HTTP transport limits inherited only by owned children."""
import resource

TARGET_NOFILE = 65536


def configure_descriptors():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = TARGET_NOFILE if hard == resource.RLIM_INFINITY else min(TARGET_NOFILE, hard)
    if target < TARGET_NOFILE:
        raise RuntimeError('Hard descriptor limit is below required 65536')
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    return {'before_soft': soft, 'hard': hard,
            'after_soft': resource.getrlimit(resource.RLIMIT_NOFILE)[0],
            'required': TARGET_NOFILE, 'scope': 'this process and its owned future children'}


def connector():
    import aiohttp
    return aiohttp.TCPConnector(limit=0, force_close=True, enable_cleanup_closed=True)


async def joined_stage(coroutines):
    import asyncio
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
