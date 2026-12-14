"""Opt-in Langfuse instrumentation that exports operational metadata only."""
from contextlib import contextmanager
from functools import wraps
import logging
import os
from .settings import remaining


logger = logging.getLogger(__name__)


@contextmanager
def observation(name, *, as_type="span", **attributes):
    if not all(os.getenv(key) for key in ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
        yield None
        return
    try:
        from langfuse import get_client

        manager = get_client().start_as_current_observation(name=name, as_type=as_type, **attributes)
        span = manager.__enter__()
    except Exception as error:
        logger.warning("Cannot start Langfuse observation (%s)", type(error).__name__)
        yield None
        return
    try:
        yield span
    except Exception as error:
        update(span, level="ERROR", status_message=type(error).__name__)
        raise
    finally:
        try:
            # Avoid attaching exception payloads, which can include request content.
            manager.__exit__(None, None, None)
        except Exception as error:
            logger.warning("Cannot finish Langfuse observation (%s)", type(error).__name__)


def update(span, **attributes):
    if span is not None:
        try:
            span.update(**attributes)
        except Exception as error:
            logger.warning("Cannot update Langfuse observation (%s)", type(error).__name__)


def graph_step(name):
    def decorate(function):
        @wraps(function)
        def run(*args, **kwargs):
            with observation(name) as span:
                result = function(*args, **kwargs)
                route = result.get("route")
                retrieval = result.get("retrieval")
                metadata = {}
                error_type = result.get("error_type")
                if route:
                    metadata["intent"] = route.intent
                if retrieval is not None:
                    metadata.update(sources=len(retrieval.items), sufficient=retrieval.sufficient)
                if name == "web-search":
                    metadata["web_status"] = "insufficient" if result.get("web_status") else "sufficient"
                if result.get("forecast"):
                    metadata["forecast_method"] = result["forecast"]["method"]
                if error_type:
                    update(span, level="WARNING", status_message=error_type, metadata=metadata)
                elif metadata:
                    update(span, metadata=metadata)
                return result
        return run
    return decorate


def invoke_model(runnable, messages, *, name, model_name):
    with observation(name, as_type="generation", model=model_name) as span:
        remaining(1)
        output = runnable.invoke(messages)
        if not isinstance(output, dict):
            return output
        raw = output.get("raw")
        usage = getattr(raw, "usage_metadata", None) or {}
        metrics = {label: usage[key] for label, key in (
            ("input", "input_tokens"), ("output", "output_tokens"), ("total", "total_tokens"),
        ) if key in usage}
        if metrics:
            update(span, usage_details=metrics)
        if output.get("parsing_error"):
            update(span, level="WARNING", status_message=type(output["parsing_error"]).__name__)
        return output.get("parsed")
