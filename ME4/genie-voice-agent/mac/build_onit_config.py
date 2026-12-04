#!/usr/bin/env python3

from pathlib import Path
import sys
import yaml


def main():
    project_dir = Path(__file__).resolve().parent.parent

    base_config_path = project_dir / "config" / "onit-genie.yaml"
    instructions_path = project_dir / "config" / "agent_instructions.md"

    runtime_dir = project_dir / ".onit-data"
    runtime_config_path = runtime_dir / "onit-genie.runtime.yaml"

    # Verify required files.
    for path in (base_config_path, instructions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    # Load the project-specific OnIt configuration.
    with base_config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError("OnIt configuration must be a YAML mapping.")

    # Load the complete project-specific answering policy.
    instructions = instructions_path.read_text(encoding="utf-8").strip()

    if not instructions:
        raise ValueError("agent_instructions.md is empty.")

    # Preserve any existing prompt_intro instead of overwriting it.
    existing_prompt = config.get("prompt_intro", "")
    if not isinstance(existing_prompt, str):
        raise ValueError("prompt_intro must be a string.")

    config["prompt_intro"] = "\n\n".join(
        part for part in (existing_prompt.strip(), instructions) if part
    )

    # Validate the expected MCP configuration before generating the file.
    mcp = config.get("mcp", {})
    servers = mcp.get("servers", [])

    server_map = {
        server.get("name"): server
        for server in servers
        if isinstance(server, dict)
    }

    required_servers = {
        "PromptsMCPServer",
        "ToolsLocalMCPServer",
        "ToolsNetMCPServer",
    }

    missing = required_servers - server_map.keys()
    if missing:
        raise ValueError(f"Missing MCP servers: {sorted(missing)}")

    local_options = server_map["ToolsLocalMCPServer"].get("options", {})

    if local_options.get("profile") != "local":
        raise ValueError("ToolsLocalMCPServer must use the local profile.")

    if not local_options.get("documents_path"):
        raise ValueError("Local documents_path is not configured.")

    runtime_dir.mkdir(parents=True, exist_ok=True)

    # Write the effective runtime configuration.
    with runtime_config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

    print("Runtime OnIt configuration generated successfully.")
    print(f"Base configuration: {base_config_path}")
    print(f"Instructions loaded: {instructions_path}")
    print(f"Runtime configuration: {runtime_config_path}")
    print(f"Instruction characters: {len(instructions)}")
    print(f"MCP servers: {', '.join(server_map.keys())}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CONFIGURATION ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
