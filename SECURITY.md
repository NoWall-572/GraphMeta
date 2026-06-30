# Security Policy

Please do not commit API keys, service tokens, raw private logs, local absolute
paths, or third-party credentials to this repository.

The public configuration files use environment-variable placeholders:

- `GRAPHMETA_API_BASE_URL`
- `GRAPHMETA_API_KEY`
- `GRAPHMETA_MODEL`
- `GRAPHMETA_VISUAL_MODEL`

If you find a leaked credential or privacy issue in a public release, rotate the
credential immediately, remove it from history, and open a private security
report with the maintainers.

