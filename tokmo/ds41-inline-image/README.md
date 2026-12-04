# 媒体处理已迁至 Shim

本开发分支已删除此处的媒体实现、旧测试与构建依赖，避免与 Shim 重复处理。
对应实现与联调测试由 `tokmo-infra/inference-gateway` 的 `develop/backend-integration` 维护。

历史实现可查 Router `c2b171e750b5e5d75cbefc0c20e82b2edf873fc4`（原生产分支）。
新 Router 只负责共享路由、P/D、KV handoff、执行计量与取消；媒体准入和转换由 Shim 的独立 CPU Worker 执行。
见 [迁移说明](../../docs/backend/shim-migration.md)。
