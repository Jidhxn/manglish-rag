"""Langfuse tracing when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set; otherwise a no-op decorator."""
import os


def _noop(*args, **kwargs):
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        return args[0]
    return lambda f: f


if os.environ.get('LANGFUSE_PUBLIC_KEY') and os.environ.get('LANGFUSE_SECRET_KEY'):
    from langfuse import observe          # reads LANGFUSE_BASE_URL (or LANGFUSE_HOST) from the environment
else:
    observe = _noop