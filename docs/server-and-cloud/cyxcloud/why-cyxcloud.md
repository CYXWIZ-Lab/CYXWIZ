---
title: Why CyxCloud
description: What CyxCloud is built for, how its design differs from Amazon S3, Google Cloud Storage, Azure Blob Storage, Storj and Filecoin, and when not to use it.
type: explanation
area: server-and-cloud
audience: user
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-11-27
related:
  - use-cyxcloud.md
  - architecture.md
  - ../../distributed-training/cloud-datasets.md
  - run-cyxcloud.md
  - storage-node.md
---

## The problem this solves

Your CyxWiz project lives on your computer. When you train on a server node,
that node needs the dataset. Sending it from your Engine for every job is
slow and ties the job to your computer staying online. A general cloud
bucket solves the storage, but then every tool in the chain needs its own
credentials, its own download step, and its own check that the bytes
arrived intact.

CyxCloud is the storage that the rest of CyxWiz already knows. The Engine
lists your datasets, a Data Input points at a file in one, and the server
node streams that file from CyxCloud with a short-lived token scoped to
that one dataset. Nothing is copied to your computer first.

## How it works

```mermaid
flowchart LR
    E[Engine] -- datasets, access tokens --> G[Gateway]
    W[Website Drive] -- HTTP API --> G
    N[Server node] -- stream one file with a token --> G
    G -- shards --> S1[Storage node]
    G -- shards --> S2[Storage node]
    G -- shards --> S3[Storage node]
```

- **People lend the disks.** Storage nodes are machines whose owners offer
  disk space with `cyxcloud node init` and `start`. A gateway manages them.
- **Erasure coding, not full copies.** The gateway cuts each file into 4 MB
  chunks and encodes every chunk into 10 data and 4 parity shards. Any 10
  of the 14 rebuild the chunk, so no node holds a whole file.
- **Every read is checked.** Each shard must hash to its id, and the rebuilt
  file must match the hash recorded at upload. A training stream ends with
  a SHA-256 the server node checks before it uses the file. A file that
  cannot be served in full fails with a clear error; it is never silently
  shortened.
- **One CyxWiz account everywhere.** The website, the Engine, the
  `cyxcloud` CLI and storage nodes all sign in with the same account.
- **You can run your own.** The gateway, the storage node, the CLI and the
  front door are open source; the repository's licence file is MIT. You can run a private
  CyxCloud on your own machines ([Run CyxCloud](run-cyxcloud.md)).

[How CyxCloud fits together](architecture.md) has the full design.

## Compared with other storage

The table compares design and features only. The other services change
over time; check their own documentation before you decide.

| | CyxCloud | Amazon S3 | Google Cloud Storage | Azure Blob Storage | Storj | Filecoin |
| --- | --- | --- | --- | --- | --- | --- |
| Who holds the disks | Storage nodes run by people who join | AWS | Google | Microsoft | Independent node operators | Independent storage providers |
| Who manages the files | One gateway per CyxCloud | AWS | Google | Microsoft | Storj's coordinating services | The Filecoin network |
| How data survives a lost disk | Reed-Solomon 10 + 4 per chunk across nodes | Copies across facilities, by storage class | Location types: region, dual-region, multi-region | Redundancy options: local, zone, geo | Erasure coding across nodes | Storage providers prove they still hold the data |
| File API | CyxWiz gRPC dataset services; S3-shaped HTTP with CyxWiz bearer tokens | The S3 REST API | JSON and XML APIs | Blob REST API and SDKs | An S3-compatible gateway and its own libraries | Storage deals; content-addressed data |
| Works with AWS S3 tools | No (no AWS signatures) | Yes | Through its XML API | No | Yes, through its gateway | — |
| Built around training datasets | Yes: datasets, per-dataset access tokens, verified streams to training nodes | General object storage | General object storage | General object storage | General object storage | General storage under storage deals |
| In the CyxWiz Engine | Data Input source, Cloud Browser, server nodes stream from it | Palette nodes exist but cannot run yet | Palette node exists but cannot run yet | Palette nodes exist but cannot run yet | Not built in | Not built in |
| Stored data encrypted | Not yet | At rest, by default | At rest, by default | At rest, by default | On the client, by default | Up to the client |
| Run the whole system yourself | Yes | No, a managed service | No, a managed service | No, a managed service | — | — |
| Source code | Open source (MIT) | Proprietary | Proprietary | Proprietary | Open source | Open source implementations |

A dash means the point is not compared here. The Engine's cloud palette
nodes are listed on [Cloud Storage nodes](../../reference/nodes/categories/cloud-storage.md).

## Design choices

- **A gateway in the middle.** One manager keeps the catalogue, places
  shards and checks every byte. It makes sign-in, access tokens and
  integrity checks simple to reason about. The cost: every byte passes
  through it, and one gateway is one point of failure.
- **Datasets first, files second.** A dataset is a named set of files with
  owners, shares and access tokens, which is what training needs. Plain
  files exist too (the website Drive, the HTTP API), but they are a separate
  store and do not become datasets on their own.
- **CyxWiz tokens, not AWS signatures.** The HTTP API reuses the CyxWiz
  sign-in, so the website and scripts need no second set of keys. The cost:
  S3 tools and SDKs do not work with it as they are.
- **Integrity over speed.** Reads rebuild and hash every chunk before they
  answer, and a range read fetches the whole file first.

## When not to use CyxCloud (yet)

- **You need a service level.** CyxCloud is experimental and offers no
  uptime or durability guarantee.
- **The data is secret or regulated.** Files are not encrypted before they
  are split, storage node owners hold readable pieces, and traffic between
  the gateway and storage nodes is not encrypted yet.
- **The network is small.** With fewer than four storage nodes, losing one
  node makes files unreadable until it returns, and lost shards are not yet
  rebuilt onto other nodes.
- **Your files are large.** One file is at most 256 MB.
- **Your tools speak S3.** The AWS CLI, boto3 and other S3 SDKs do not work
  with CyxCloud without changes. Use the `cyxcloud` CLI or plain HTTP
  ([Use CyxCloud](use-cyxcloud.md#use-the-http-api)).
- **You need multipart uploads, versioning, presigned links or paged
  listings.** The HTTP API does not have them.

## Related

- [Use CyxCloud](use-cyxcloud.md)
- [How CyxCloud fits together](architecture.md)
- [Train from a CyxCloud dataset](../../distributed-training/cloud-datasets.md)
