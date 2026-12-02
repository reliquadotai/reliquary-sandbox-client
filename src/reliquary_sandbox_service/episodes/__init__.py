"""Signed episode gateway: open, call, finish, grade, sign.

Public here: `env_package_of` and `bridged_env_package_of`, the env package identities
validators allow-list."""

# The gateway's reliquary-sandbox installs modules into this package from its own tree.
__path__ = __import__("pkgutil").extend_path(__path__, __name__)

from .registry import bridged_env_package_of, env_package_of

__all__ = ["bridged_env_package_of", "env_package_of"]
