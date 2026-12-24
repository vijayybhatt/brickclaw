# Contributing to BrickClaw

Thank you for contributing to **BrickClaw**!

## Ways to Contribute

- **Channel Adapters:** Build thin adapters on top of `AgentChannelGateway` (Cell 7) for MS Teams (using the built-in `ApprovalCard.to_adaptive_card()` helper), Slack, Discord, or an internal web app.
- **Databricks Tools:** Add high-leverage tools in Cell 5 with proper `@register_tool` tiering (`1` = read, `2` = constructive write, `3` = destructive/privileged).
- **Hardware Profiles:** Share verified `llama.cpp` build flags (`-DCMAKE_CUDA_ARCHITECTURES`) and KV-cache profiles for additional GPU architectures (H100, A100, L4, T4, etc.).
- **Docs & Examples:** Improve setup guides, add example prompts, or document troubleshooting tips.

## Security Guidelines

- **Never commit secrets:** Do not include Databricks PATs (`dapi...`), Telegram bot tokens, Hugging Face tokens, personal Telegram user IDs, or private workspace URLs/Volume paths.
- Use `load_secret(...)` (env → Databricks Secret Scope → notebook widget) for all credentials and environment-specific paths.
- Keep all destructive operations gated as **Tier 3** so they always require explicit human approval.

## Submitting a Pull Request

1. Fork the repository and create a feature branch.
2. Make your changes cleanly and test against your Databricks workspace.
3. Verify no secrets are committed and Python syntax is valid:
   ```bash
   python -c "import ast; ast.parse(open('Databricks_agent.py', encoding='utf-8').read())"
   ```
4. Open a pull request describing what changed and why.
