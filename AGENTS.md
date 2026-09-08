# 🤖 AI Agent Engineering Guidelines

1. **Embedded Edge Constraints:** Never introduce heavy GUI dependencies in worker loops. Always allow `--no-display` headless execution for Jetson.
2. **Real-time Memory Safety:** Avoid dynamic array reallocation in the per-frame loop (`process_frame`). Pre-allocate circular buffers.
3. **Deterministic Testing:** Mock camera feeds using synthetic coordinate fixtures in `tests/`.
