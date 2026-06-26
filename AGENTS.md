# Critical Rules

## 禁止的操作
- **永远不要执行 `pkill -9 -f sglang` 或任何包含 `sglang` 的 kill 命令**：当前容器名包含 `sglang`，执行后会杀死容器自身。
- 如需停止 server，只能 kill 具体的进程 PID，不要用进程名匹配。
