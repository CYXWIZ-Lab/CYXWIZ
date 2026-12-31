kind: security
area: server-and-cloud
page: server-and-cloud/ports.md

**A server node no longer opens a shell or serves models to the network by itself.** The terminal service on port 50053, which on Linux and macOS gave a shell to anyone who could reach it, is removed. Model deployment (50056), inference (50057) and the HTTP API (8082) do not check who calls yet, so they now answer the node's own machine only. To serve a network you trust, set `network.deployment_address`, `network.inference_address` or the new `network.http_api_address`; the node's log warns at each start while one is open. **If you already run a node**, your config file may still open the first two: set `network.deployment_address` to `127.0.0.1:50056` and `network.inference_address` to `127.0.0.1:50057`. The setting `network.terminal_address` is no longer read.
