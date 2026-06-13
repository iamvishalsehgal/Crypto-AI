"""Allow ``python -m omnitrade.mcp`` as shortcut for ``python -m omnitrade.mcp.server``."""

from omnitrade.mcp.server import main

if __name__ == "__main__":
    main()
