"""Local speech recognition. Native inference lives only in the worker process."""

# The CLI needs these choices before it knows whether it will process any media.
MODELS = ("large-v3-turbo", "small", "base", "tiny")
