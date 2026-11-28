# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` | Yes |
| `0.2.1` | Security fixes only |
| `<= 0.2.0` | No (upgrade to `>= 0.2.1`) |

## Built-In Security Guarantees

`mas-architect` enforces defense-in-depth across its intake, LLM HTTP transport, governance engine, and scaffold compiler:

- **Zero-Import Environment Discovery:** `mas-architect discover` inspects static `.dist-info` metadata (`importlib.metadata`) and absolute `PATH` directories—never importing untrusted workspace modules or relative binaries.
- **Hardened LLM Transport:** Refuses cross-origin HTTP redirects on authenticated requests (preventing `x-api-key` / `Bearer` exfiltration), requires `https://` for remote endpoints, bounds responses to 2 MiB, and redacts secret tokens from error messages.
- **Prompt-Injection Monotonic Safety Floors:** Untrusted PRD text is isolated inside per-call cryptographic nonce tags, and LLM profile extraction cannot downgrade heuristic `high` risk, wipe compliance standards, or escalate `autonomy_preference` to `high`.
- **Strict Privilege & Symlink Boundaries:** Read-only agents (`can_write: false`) are never promoted to writing roles; all scaffold writes enforce `O_NOFOLLOW` and path-containment checks; Docker scaffolds include `.dockerignore` (excluding `.env`) and run as non-root users.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via [GitHub Security Advisories](https://github.com/Pokegodalden/mas-architect/security/advisories/new) rather than opening a public issue. Include reproduction steps and affected CLI/API arguments.
