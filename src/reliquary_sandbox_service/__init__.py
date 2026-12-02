"""Self-hosted isolated workspace service."""

# The gateway's reliquary-sandbox installs modules into this package from its own tree.
__path__ = __import__("pkgutil").extend_path(__path__, __name__)
