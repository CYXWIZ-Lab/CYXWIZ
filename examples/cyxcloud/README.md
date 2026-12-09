# CyxCloud examples

Small scripts that store files in CyxCloud and get them back, in the three
ways [Use CyxCloud](../../docs/server-and-cloud/cyxcloud/use-cyxcloud.md)
describes. Every file they upload is mock data they generate themselves (a
few short text and CSV files). Nothing is downloaded from elsewhere.

| File | What it shows |
| --- | --- |
| `make_sample_files.py` | Writes three small mock files into a folder (used by the CLI walks) |
| `cli_walk.sh` | The `cyxcloud` CLI in bash: sign in, `dataset put`, `ls`, `info`, `get`, compare, `rm` |
| `cli_walk.ps1` | The same walk in PowerShell |
| `http_walk.py` | The HTTP API under `/s3/` with Python's standard library: find your bucket, PUT, list, GET, range GET, HEAD, DELETE |
| `http_walk.sh` | The same HTTP API with curl, for one file |

## You need

- A CyxWiz account and the address of a CyxCloud server with at least one
  storage node online. The examples use `https://cloud.example.com`; put
  your own server there.
- For the CLI walks: `cyxcloud` on `PATH` (from a CyxCloud release, or
  `cargo build --release -p cyxcloud-cli` in a CyxCloud clone) and Python 3.
- For the HTTP walks: Python 3 (and curl for `http_walk.sh`), and a token:
  sign in once with `cyxcloud login --server https://cloud.example.com`, or
  set `CYXCLOUD_TOKEN` to a sign-in token or an API key with
  `storage:read`, `storage:write` and `storage:delete`.

## Run

```bash
# The CLI: datasets
CYXCLOUD_SERVER=https://cloud.example.com bash examples/cyxcloud/cli_walk.sh

# The HTTP API: files in your bucket (the same bucket as the website Drive)
python examples/cyxcloud/http_walk.py --url https://cloud.example.com
CYXCLOUD_URL=https://cloud.example.com bash examples/cyxcloud/http_walk.sh
```

```powershell
$env:CYXCLOUD_SERVER = 'https://cloud.example.com'
.\examples\cyxcloud\cli_walk.ps1
```

Without a front door, give the HTTP walks the gateway's HTTP port,
`http://HOST:8180`. Plain `http://` is for this machine or a private
network only. For a server with a private CA, pass `--ca-cert ca.crt` to
`http_walk.py`, or set `CYXCLOUD_CA_CERT` for `http_walk.sh`.

Each walk cleans up after itself: the CLI walks remove their dataset, and
the HTTP walks delete their files (`http_walk.py --keep` leaves them).
`cyxcloud dataset rm` removes the dataset, but its files stay stored on the
gateway; no command deletes them yet.

## Why not the AWS CLI or boto3

The gateway's HTTP API accepts only `Authorization: Bearer <CyxWiz token>`.
The AWS CLI, boto3 and other S3 SDKs sign requests with AWS Signature
Version 4, which the gateway refuses with `401 Unauthenticated`. These
examples use plain HTTP for that reason.

## Tested how

The scripts pass their syntax checks (`python -m py_compile`, `bash -n`, and
the PowerShell parser). They were written from the CyxCloud gateway and
CLI source. The HTTP walks ran against a small stand-in server built from the gateway's route code; none has yet run against a live gateway. If one
fails against your server, the message names the request and the gateway's
answer.
