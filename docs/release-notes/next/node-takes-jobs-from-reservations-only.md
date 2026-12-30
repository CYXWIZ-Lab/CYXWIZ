kind: security
area: server-and-cloud
page: server-and-cloud/security.md

**A server node takes jobs only from the Engine that reserved it.** Port 50055, where a node accepted a job from anyone who reached it, is closed: nothing used it any more. The options `--tls`, `--tls-cert`, `--tls-key`, `--tls-ca` and `--tls-auto`, the settings `network.node_service_address`, `network.enable_tls`, `cert_path`, `key_path` and `ca_path`, and **Serve this node's API over TLS** in the window protected that port alone and are gone with it; the node names settings it no longer knows in its log. You can close 50055 in the node's firewall.
