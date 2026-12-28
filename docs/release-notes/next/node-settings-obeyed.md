kind: fix
area: server-and-cloud
page: server-and-cloud/server-node/settings.md

**A server node now does what its settings say.** Until now the daemon read most of `server_config.yaml` and ignored it. The node's name and region reach the Engine's node list, `training.enabled` and `training.max_concurrent_jobs` decide which jobs it takes (it used to take up to ten whatever you set) and follow at once when you save them, `deployment.enabled: false` really closes the model services, and `logging.level` and `logging.file` work: the daemon keeps a log file, and the **Logs** page shows its lines with their level. A key the node does not know is named in the log. Settings that never did anything are gone: GPU Allocation, Require Authentication, Default Rate Limit, `node.id` and `deployment.max_loaded_models`. **If you already run a node**, look at `node.name` and `node.region` in your file: other people now see them.
