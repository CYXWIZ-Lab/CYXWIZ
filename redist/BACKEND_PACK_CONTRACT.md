# CyxWiz Backend Pack Contract

## Status

Schema 1 is the frozen desktop release boundary for Ticket 88.
The implementation is dependency-free and lives in
`scripts/backend_pack_contract.py`. A schema change requires a new
`schema_version`; readers must fail closed on unknown versions or fields.
Manifest schema 2 adds plugin packs only (see Plugin Packs); schema-1 base and
backend-pack manifests are unchanged.

## Runtime Layout

CyxWiz owns one application-local runtime root selected by an app-level native
bootstrapper:

```text
cyxwiz-runtime-bootstrapper[.exe]     # app-level launcher
cyxwiz-product-removal-finalizer[.exe] # copied out for deferred removal
cyxwiz-installer[.exe]
cyxwiz-backend-pack-installer[.exe]
runtime/
  trust/
    trusted-keys.json
  catalogs/
    current.json
    manifests/
      <pack-id>.json
  base/
    <base-pack-id>/
  packs/
    cuda/<pack-id>/
    opencl/<pack-id>/
    oneapi/<pack-id>/
  plugins/
    <plugin-id>/<pack-id>/
  staging/
    <transaction-id>/
  rollback/
    <runtime-set-id>/
  active-runtime.json
  active-plugins.json
```

The stable bootstrapper is installed beside `runtime/` and retained inside the
signed versioned base as its verified publication source. Fresh base delivery
rechecks its signed size/hash and atomically publishes it before activating
`active-runtime.json`. It resolves the selected Engine from that state; a base
archive does not contain an independently launchable PATH-mutating script.
The bootstrapper resolves installer/repair executables from the active base so
the full GUI and helper dependency closure stays versioned instead of being
duplicated at the product root. The helper remains a separate process that
does not link the backend or ArrayFire runtime, so it can replace an inactive
pack without keeping any pack DLL loaded.

Windows and POSIX launchers enforce the same state and child-process contract.
Linux and macOS resolve the active base through the shared runtime validator,
replace inherited loader paths with only the active package directories,
remove ArrayFire, Python, and loader-injection overrides, and use exact
`fork`/`exec` argument vectors for Engine, Installer, and deferred Repair.
They do not invoke a shell or restore the legacy PATH-mutating launch script.

Product integration is published only after the CPU base and stable launcher
pass signed delivery and qualification. Windows registers Start Menu links and
an Apps & Features maintenance entry in the selected user or machine scope;
Linux publishes `.desktop` entries in the matching applications directory;
macOS publishes Engine and Installer `.app` bundles in the product root. These
entries always target the stable bootstrapper, with maintenance using
`--installer`, and never modify global loader variables. Registration failure
does not invalidate an already qualified runtime, but it is surfaced as a
warning so repair can retry it. Full product removal is not implied by this
registration boundary.

Unregistration is a separate idempotent OS-adapter operation. It removes only
the selected-scope CyxWiz registration entries and rejects altered Linux or
macOS integration instead of recursively deleting unknown content. It does not
remove `runtime/`, immutable bases, backend packs, or the product root; those
belong to the later full-product removal transaction.

Registration atomically publishes `.cyxwiz-installation.json` in the normalized
product root before OS integration. Schema 1 contains only the receipt kind, a
32-character lowercase hexadecimal installation ID, the exact UTF-8 product
root, and the current-user or all-users scope. The document is bounded to
16 KiB, must be a regular non-symlink file, rejects unknown fields, and is not
silently replaced when invalid. Re-registration preserves the existing ID and
locks the scope. Unregistration and full-product removal fail closed unless the
receipt still belongs to the requested root and scope. A later removal
finalizer must independently pin and revalidate the active runtime set and
generation; the receipt alone never authorizes recursive deletion.

Removal authorization is a separate non-destructive boundary. Capture requires
the product root to be an exact direct directory rather than a symlinked or
lexically redirected path, and requires an exact regular stable launcher plus
a fully resolvable active runtime. It pins the receipt ID, scope, runtime set,
generation, base pack, and sorted optional-pack inventory. Revalidation repeats
all path, receipt, launcher, and runtime resolution and rejects any difference.
Only a deferred finalizer may consume that typed authorization to quarantine a
product root after the installer and stable bootstrapper have exited.

The cross-process handoff is `.cyxwiz-removal-request.json` in the product root.
It is a regular non-symlink file bounded to 64 KiB and atomically published only
after fresh removal authorization succeeds. Schema 1 contains exactly the
request kind, normalized install root, scope, receipt ID, and complete pinned
runtime identity. Loading rejects unknown fields, malformed values, copied
roots, and any request made stale by receipt, launcher, or runtime changes. The
request is intent plus pinned state, not ownership evidence and not independent
deletion authority. A fresh explicit confirmation may replace it; the receipt
remains immutable across that operation.

The signed CPU base includes a small
`cyxwiz-product-removal-finalizer[.exe]`. It accepts only the exact install root
and an inherited native pipe token. The read token is owned by the finalizer;
the stable bootstrapper owns the sole write token until process exit. The
finalizer treats only EOF as the lifetime boundary, rejects pipe data or wait
errors, closes its token, and then reloads the durable request so authorization
cannot be carried across the wait unchecked. On Windows it is built with the
static CRT and has no product-local runtime DLL dependency. This boundary is
non-destructive. The detached scheduler bounds the source to 16 MiB and copies
it without following a
reparse point or symlink into a newly created temporary directory, passes only
the pipe read token, and retains the write token under explicit parent-process
ownership. Windows restricts inheritance with
`PROC_THREAD_ATTRIBUTE_HANDLE_LIST`; POSIX uses a double fork plus exact
`execv`. The scheduler is not invoked by the stable bootstrapper until the
cleanup transaction is complete.

Product deactivation is one atomic sibling rename from the exact install root
to `.cyxwiz-removing-<install-id>`. The transaction revalidates authorization
immediately before the rename, refuses any pre-existing destination, and never
merges or overwrites content. After rename it validates the relocated regular
receipt against the original root, pinned installation ID, and scope; failure
attempts rollback. The quarantine module performs no recursive cleanup. A
separate platform adapter must remove entries without following symlinks,
junctions, reparse points, or mounted filesystems and must preserve recovery
evidence until all other owned content is gone.

Cleanup performs a complete bounded preflight before mutation: at most 256
directory levels and one million entries. POSIX uses directory-relative
`openat`, `fstatat(AT_SYMLINK_NOFOLLOW)`, inode/device comparison, and
`unlinkat`; a different filesystem device is rejected and symbolic links are
unlinked without traversal. Windows pins direct directory handles without
delete sharing, rejects reparse traversal, and deletes exact opened entries so
junctions and reparse points are removed as links. Payload failure retains both
`.cyxwiz-removal-request.json` and `.cyxwiz-installation.json`. After payload is
empty, cleanup removes the request, then the receipt, then the verified empty
quarantine root. A retry may complete if request evidence was already removed,
but never proceeds without the relocated ownership receipt.

The graphical `cyxwiz-installer` component manager remains in the signed
versioned base and is resolved by the stable bootstrapper (`.exe` on Windows).
It owns Recommended, CPU-only, and Custom package consent and launches the
same-base signed delivery helper with an exact pack ID.
It uses a portable ImGui/GLFW shell and a narrow desktop adapter; it must not
link the CyxWiz compute backend or ArrayFire. Windows uses WinHTTP and
`CreateProcessW`; Linux and macOS use the same certificate-verifying HTTPS
client and an exact `fork`/`exec` helper invocation. All three preserve the
same signed catalog, immutable staging, isolated qualification, atomic
activation, and no-global-environment contract. Recommendation is deliberately
conservative: an OS with no trusted hardware classification defaults to the
CPU-only choice instead of guessing an accelerator pack.

A fresh setup may keep its app-bundled trust store and signed catalog under a
separate absolute metadata root while the customer selects an empty runtime
destination. The exact helper verifies that source, publishes the parsed trust
store and verified manifest files into the destination cache with the signed
catalog published last, and only then stages and qualifies the CPU base.
Maintenance reads metadata from the installed runtime cache. Current-user
installation is the least-privilege default; an all-users scope is an explicit
choice and requires platform authorization. Neither scope changes the global
loader environment.

Installer packaging accepts that app-bundled source through
`CYXWIZ_INSTALLER_BOOTSTRAP_METADATA_DIR`. Its contents are installed below
`runtime/` and must contain `trust/trusted-keys.json`,
`catalogs/current.json`, and one cached manifest for every catalog entry. A
staged installer without a verified CPU base and at least one optional pack is
not a production-capable component manager and must fail package verification.
Release jobs provide release-signed metadata; native CI uses ephemeral keys and
`packages.invalid` URLs only to exercise parsing, signatures, and UI discovery.

The CPU backend is part of the required base and cannot be represented as an
optional pack. A process resolves exactly one base and at most one pack per
optional backend. Activation replaces `active-runtime.json` atomically only
after all staged files, notices, manifests, and compatibility gates pass.

No normal workflow modifies the machine-wide `PATH`, `LD_LIBRARY_PATH`, or
equivalent. The launcher supplies a bounded child-only loader environment.
Hardware drivers and vendor providers remain host prerequisites.

`trusted-keys.json` is an app-bundled schema-1 document with exactly
`schema_version` and `keys`. Each key entry contains exactly `key_id`,
`algorithm=ed25519`, the 32-byte raw public key as 43-character unpadded
base64url, one or more unique roles (`catalog`, `pack`, `installer`), and a
boolean `revoked`. The installer role authorizes only the first-stage setup
descriptor; it does not authorize a catalog or backend-pack manifest. Key IDs
are unique, private keys are never present, and unknown fields or roles fail
closed. Application updates may revoke a bundled key; catalog policy
independently blocks or revokes individual packs.

## Signed Envelope

Pack manifests and catalogs use the same envelope:

```json
{
  "schema_version": 1,
  "kind": "cyxwiz-backend-pack-manifest",
  "signed": {},
  "signatures": [
    {
      "key_id": "release-2026",
      "algorithm": "ed25519",
      "value": "<unpadded-base64url-signature>"
    }
  ]
}
```

The signature input is the UTF-8 result of `canonical_json_bytes(signed)`.
Schema 1 permits no floating-point values, sorts object keys, removes
insignificant whitespace, and preserves array order. The signature and hash
implementations are release-tool concerns; runtime code consumes only a
reviewed verifier and never private signing keys.

HTTPS protects transport but is not package authenticity. A pack is trusted
only when its manifest signature chains to the app-bundled trust root, its
catalog entry is current and signed, and its archive and component hashes
match.

Schema 1 resolves a pack archive beside its signed manifest. For an online
entry, replace the final path segment of the catalog-authorized HTTPS manifest
URL with the manifest's signed `archive.file_name`; credentials, queries,
fragments, directory-valued manifest URLs, and nested archive names are
rejected. Offline media places that same archive file beside its copied signed
manifest. This deterministic rule is the only implicit artifact-source
mapping and introduces no unsigned mirror authority. Redirect authority is
code-owned and limited to the one canonical GitHub Release case below; signed
metadata cannot expand it.

Online and offline artifacts enter one acquisition transaction. The service
writes only to a sibling `.part` file, resumes from its retained byte length,
requires the signed final byte size and SHA-256, flushes the completed file,
and atomically publishes it without replacing an existing destination. HTTPS
requests reject credentials and fragments, disable automatic redirects, use
bounded timeouts, and require exact `Content-Length` plus exact
`Content-Range` for a resume. A canonical immutable
`https://github.com/OWNER/REPOSITORY/releases/download/TAG/ASSET` request may
manually follow one `302` only to
`https://release-assets.githubusercontent.com/github-production-release-asset/...`.
The destination query is request-local and is never persisted or logged.
Every other redirect, status, source shape, destination authority, and second
hop fails before body consumption. The destination request forwards no origin
credentials or cookies and replays only the exact Range header when resuming.
A changed remote object is rejected by the final signed hash.

ZIP extraction accepts only regular, non-link entries whose canonical UTF-8
paths, sizes, and case-folded uniqueness exactly match the signed component
inventory. Directory, traversal, drive/ADS, sparse, hard-link, symbolic-link,
duplicate, missing, and unexpected entries fail closed. Extracted bytes and
free-space/caller budgets are bounded before activation, every component is
rehashed, and any failed or cancelled extraction removes its private staging
directory.

## Pack Manifest

The signed pack body contains exactly:

- `pack_id`, `pack_kind`, `backend`, and `package_version`;
- `platform`, `architecture`, and `runtime_set_id`;
- compatible CyxWiz release minimum/maximum;
- exact ArrayFire version and ABI identity;
- companion base ID and conflicting pack IDs;
- compatibility requirements and release support state;
- every component path, byte size, SHA-256, source, and executable flag;
- license/notice entries that reference packaged component paths;
- archive file name, byte size, and SHA-256;
- generation time in UTC.

`pack_kind=base` requires `backend=cpu` and a null companion base. Every
`backend_pack` requires a distinct companion base. Component paths are
canonical relative POSIX paths. Absolute paths, drive prefixes, backslashes,
`.`/`..`, and case-insensitive duplicates are rejected before extraction.
Installer-supplied scripts are not an extension mechanism and unknown fields
fail closed.

The compatibility object contains:

- required device kinds and CPU features;
- provider types;
- minimum and tested driver ranges;
- minimum physical-identity confidence required for cross-backend matching;
- eligible recommendation-target backends (never automatic substitution);
- Ticket 91 operation-matrix ID;
- training-certification scope;
- `supported`, `diagnostic`, `blocked`, or `revoked` support status.

Physical identity and confidence are measured locally by Ticket 89/91. They
are not copied from a catalog as authorization. A catalog can constrain
device kind, provider, driver, runtime, and matrix requirements; the local
qualification cache proves the exact machine route.

## Compatibility Decision Boundary

`BackendPackCompatibilityDecision` is the shared immutable-value vocabulary
for catalog-to-machine decisions. It keeps these axes independent:

- signed catalog support;
- machine eligibility (`unknown`, `compatible`, or `incompatible`);
- install recommendation;
- local package state and integrity;
- exact-route verification requirement and outcome;
- Ticket 91 training authorization;
- Ticket 89 measured-performance status; and
- the compatibility rule and bounded remediation category.

The default decision has unknown eligibility, is not offered or measured, has
not been verified or authorized, and requires verification. No field implies
another: compatibility does not authorize execution, installation does not
prove compatibility, passed verification does not claim fastest performance,
and diagnostic override is not certified or recommended. The matched physical
fingerprint is internal evidence for route reconciliation and invalidation; UI
and support serializers must not expose it. The compatibility layer returns a
value only. It does not select, download, stage, activate, or switch a route.

Evaluation is deterministic and fail-closed. Signed support, target platform,
and architecture are checked before runtime-set, companion-base, ArrayFire ABI,
device kind, provider type, CPU feature, physical-identity confidence, and
minimum-driver constraints. A required CPU base can be compatible from its
signed platform identity without a preinstalled runtime. An optional pack
requires the active base or the base selected in the same installer plan.

Missing machine facts produce `unknown`, never a fabricated incompatibility.
A known mismatch produces `incompatible`; blocked or revoked catalog policy is
never overridden locally. Falling outside a declared tested-driver range keeps
an otherwise compatible pack available for isolated verification, while a
proven minimum-driver failure requires driver remediation. Ambiguous equally
confident physical-device matches remain unknown instead of binding a pack to
an arbitrary route.

The evaluator does not consume route-verification, training-authorization, or
benchmark outcomes. Consequently, an isolated oneAPI crash can mark that exact
local route as crashed and unauthorized without rewriting signed oneAPI support
or the compatibility result for other machines. A preferred recommendation is
assigned only after comparable verified benchmark evidence exists.

The component-manager catalog adapter attaches one compatibility decision to
every verified manifest record. A proven-incompatible or `not_offered` pack is
not selectable and cannot enter an install plan. A supported pack with missing
machine facts remains visible in Custom so the user can explicitly install and
verify it; unknown is not silently converted into incompatible. Recommended is
derived only from the decision's typed recommendation. Display-adapter vendor
names, provider presence, and catalog availability alone never create a
recommendation. Comparable benchmark evidence may promote a verified pack only
when its signed `recommendation_targets` explicitly includes that backend.
The graphical component list renders only bounded customer-facing status,
reason, and remediation text derived from these typed fields. It never displays
matrix IDs, internal ticket labels, raw counters, or physical fingerprints.

## Catalog

The signed catalog body contains exactly:

- catalog ID, creation time, and expiry time;
- minimum supported CyxWiz client version;
- pack ID, HTTPS manifest URL, manifest SHA-256, signing-key ID, and support
  status for each published pack.

Duplicate pack IDs, insecure URLs, unknown states, expired catalogs, revoked
keys, and unsupported client versions fail closed. Offline installation uses
the same signed catalog and manifests copied onto trusted media; it does not
introduce an unsigned metadata format.

The application-local catalog cache has one deterministic read boundary:
`catalogs/current.json` is the complete current signed catalog envelope and
`catalogs/manifests/<pack-id>.json` is the cached signed manifest authorized by
that catalog entry. Metadata publication replaces complete files atomically;
the runtime never follows a mutable unsigned pointer or derives a manifest path
from its HTTPS host. A valid catalog remains browsable when an individual
manifest is absent or invalid, but delivery for that entry stays disabled.

Release assembly emits two views from the same verified bytes. The hosted view
places each signed archive beside its catalog-authorized manifest under
`catalogs/manifests/`. The bootstrap view contains the app-bundled trust root,
the identical signed catalog, and the identical signed manifests but excludes
archives. The small installer consumes the bootstrap view and downloads
archives only after explicit selection. Repository publication is atomic and
must reject an untrusted signature, archive hash/size mismatch, missing
companion base, runtime-set/ABI mismatch, ambiguous signing key, or catalog
private key that does not match the bundled public trust root.

## Enterprise, Offline, and Proxy Policy

Runtime inspection is local-only. `show backend packs`,
`show backend compatibility`, and `show backend support-bundle [1-100]` read
the active runtime, local signed catalog cache, retained device inventory, and
qualification snapshot without opening a network connection or starting a
probe. The bounded support output is shareable text: it omits filesystem
paths, catalog URLs, proxy values, credentials, tokens, and internal ticket
keys, and it never uploads automatically.

An enterprise administrator can install without network access by placing the
unchanged signed catalog at `catalogs/current.json`, each unchanged signed
manifest at `catalogs/manifests/<pack-id>.json`, and the signed archive beside
its manifest. The exact packaged helper is then invoked with an absolute
runtime root, one catalog-authorized pack ID, and `--offline`. Offline mode
uses the same signature, release-policy, byte-size, SHA-256, extraction,
qualification, and atomic-activation checks as HTTPS delivery. It does not
accept an unsigned catalog, a rewritten URL, or a local trust override.

Online acquisition begins only after explicit installer consent. On Windows,
WinHTTP uses the operating system's automatic proxy configuration. On Linux
and macOS, schema 1 uses direct certificate-verified HTTPS and has no explicit
proxy-credential input; proxy-only deployments must use the offline workflow.
Proxy URLs and credentials are never catalog or manifest fields and must not
be copied into support output. Automatic redirects remain disabled on every
platform; only the code-owned one-hop GitHub Release policy above is eligible.
Failure to reach the network leaves the verified local catalog and installed
runtime inspectable and does not downgrade to unsigned metadata.

The graphical installer's explicit Refresh action may fetch a configured
HTTPS catalog and its referenced manifests. Each document is bounded to 16
MiB. The packaged trust store verifies the catalog signature, catalog policy,
manifest digest, manifest signature, client version, platform, and
architecture before publication. Verified manifests are atomically published
first and the catalog last under the selected runtime root, never beside the
installer executable; any source, verification, or publication failure leaves
the previous verified catalog authoritative. The refresh reads a manifest as
each kind of pack (backend pack, base, plugin pack), as the local catalog read
does.

Once the catalog's signature, expiry and policy are verified, one manifest
cannot stop it. Manifests are fetched from the mirror, so whoever controls the
mirror could otherwise, without any key, withhold or damage a single manifest
and keep a newly signed catalog, its blocks and revocations included, from
every client until the old catalog expires. Each of these therefore costs only
its own entry:

- the manifest cannot be downloaded;
- the downloaded manifest's SHA-256 differs from the one the signed catalog
  names;
- the manifest is the one the catalog names, but this client refuses it (a
  format it does not know, a signing key it does not trust).

That entry is listed with its reason and without delivery, its manifest is not
published, and the verified catalog is published with the other entries. The
refresh reports how many entries were not delivered for each reason, and a
later refresh heals them. Nothing unverified is offered: a catalog that does
not verify publishes nothing, and the catalog read verifies every cached
manifest against the current catalog's SHA-256 again, so a manifest cached
from an earlier catalog is offered only if the current catalog still names
exactly those bytes. The catalog endpoint must be
direct HTTPS or an exact immutable canonical GitHub Release asset URL accepted
by the one-hop policy. Production builds configure it with
`CYXWIZ_INSTALLER_CATALOG_URL`; local integration runs may override it with
`--catalog-url`.

## Active Runtime

`active-runtime.json` is local transaction state, not signed publication
metadata. It records schema version, runtime-set ID, monotonic generation,
base-pack ID, and at most one pack ID for each optional backend. It never
stores mutable device ordinals or qualification verdicts.

Pack activation supplies pack/runtime identity to Ticket 91 and invalidates
only affected route evidence. Ticket 91 remains the sole owner of isolated
verification, route diagnostics, training authorization, and selected-route
configuration.

The non-GUI lifecycle service is the composition boundary for catalog read,
exact user-selected pack delivery, extraction, staging, qualification policy,
activation, rollback, repair, and removal. It exposes the verified catalog to
hardware-aware recommendation consumers but never silently selects a pack.
Before qualification it constructs the exact prospective runtime identity and
passes that identity to the shared qualification adapter. It activates only a
`supported` pack with a qualified result, and only if the active runtime state
is unchanged when qualification completes. Diagnostic, missing-adapter,
failed, cancelled, and stale-evidence results leave a complete pack inactive.

## Plugin Packs

A plugin pack delivers one Engine plugin together with the runtime it needs (for
example the MuJoCo simulation plugin and `mujoco.dll`). It reuses the signed
envelope, trust roles, catalog entry, acquisition, extraction, staging,
rollback and removal of backend packs, but it is not part of the ArrayFire
runtime set and needs no route qualification.

Its manifest uses envelope `schema_version` 2 with the same
`cyxwiz-backend-pack-manifest` kind. The signed body contains exactly:

- `pack_id`, `pack_kind=plugin_pack`, `plugin_id` (the `plugin.json` id) and
  `package_version`;
- optionally `plugin_name` and `plugin_description` (see below);
- optionally `plugin_requires`, the plugin IDs of the add-ons it needs (see
  below);
- `platform` and `architecture`;
- compatible CyxWiz release minimum/maximum;
- the companion base ID (required: the plugin uses that base's shared
  libraries and never ships its own copies) and conflicting pack IDs;
- `support_status`;
- components, licenses and archive, with the schema-1 rules;
- generation time in UTC.

`plugin_name` and `plugin_description` are the plugin's own `name` and
`description` from its `plugin.json`, copied by packaging and signed with the
pack. The add-on cards, the Installer, the uninstall confirmation and the
Engine's log call the add-on by them, so any plugin pack shows under its own
words without the Engine knowing it. Each is optional on its own (a
`plugin.json` without one, or a pack made before these fields): the add-on is
then called by the wording the release has for an add-on it expects, else by
its plugin ID. Every screen names an add-on by the same words: those of the
plugin's newest pack that carries a name (by the signed `generated_utc`), from
the catalog's packs and the installed one together. Equal times are usual; the
choice is then a pack this Engine release can take before one for another
release, the higher `package_version`, and last the pack ID, never the order
of a list.

When present, each is well-formed UTF-8 of at most 128 bytes for the name and
512 for the description, and not blank (something other than spaces). It has
no control character (U+0000-U+001F, U+007F, U+0080-U+009F), no format
character (Unicode category Cf: soft hyphen, zero-width characters, direction
marks, embeddings, overrides and isolates, tags) and no line or paragraph
separator: such characters do not show and can make one name read as another.
A lone surrogate is not text. The zero-width non-joiner and joiner (U+200C,
U+200D) are format characters and are refused for now, so some Persian, Indic
and Sinhala names, and emoji joined into one sign, cannot be written as a
plugin name yet. A later change may allow them where the IDNA contextual
rules do (RFC 5892, Appendix A.1 and A.2), in both lists together and with
cases for both suites. Anything else fails closed, in packaging and in
the verifier, which apply one fixed list of code points
(`display_text` in `redist/scripts/backend_pack_contract.py`,
`IsPluginDisplayText` in the bootstrapper) and run the same cases
(`redist/tests/fixtures/plugin_display_text_cases.json`).

`plugin_requires` is an array of the plugin IDs of the add-ons this plugin
needs. Packaging writes it from `dependencies` in `plugin.json`, whose entries
are `{"id", "version"}`: the IDs only, sorted by bytes, each once. A plugin
without dependencies leaves the field out; an empty array is refused, as an
empty name is. Each entry obeys the identifier rule of `plugin_id`, and the
pack's own `plugin_id` is never in the array. Anything else fails closed, in
packaging (`plugin_requires` in `redist/scripts/backend_pack_contract.py`) and
in the verifier (`ReadPluginRequires` in the bootstrapper), which run the same
cases (`redist/tests/fixtures/plugin_requires_cases.json`).

The rule for a plugin's author and for a release:

- Every ID in `dependencies` becomes an entry of `plugin_requires`. There is
  no way to list a dependency and keep it out of the pack.
- An ID that is not a canonical lower-case identifier (`a-z` or `0-9` first,
  then up to 127 of `a-z`, `0-9`, `.`, `_`, `-`) fails packaging: no pack is
  built. The ID is not changed to lower case for you.
- The Installer offers an add-on only when the same signed release offers
  every add-on it needs, through the chain, or that one is installed already
  for this CPU base and its files are intact. A release therefore publishes
  the packs of all the plugins that its plugins depend on.

The field says which add-ons belong together, so that the Installer selects,
orders, and uninstalls them together. It carries no versions: the version rule
stays in the signed `plugin.json`, which the Engine checks when the plugin
starts. An ID the catalog does not offer does not make the manifest invalid;
the Installer then does not offer the pack that needs it, and says why.

`plugin_name`, `plugin_description` and `plugin_requires` are the only
optional fields: every other field is required and no further field is
accepted.

### Adding a signed field

A reader checks the signed body against an exact set of keys, so a manifest
with a field the reader does not know is refused by that reader. This is what
makes a later field safe to rely on, and it sets a rule for adding one:

- `plugin_name`, `plugin_description` and `plugin_requires` are the last
  fields added to envelope schema 2 without a schema change. That was possible
  only because no release had shipped a reader of plugin packs before them.
- From the first release that ships plugin packs, envelope schema 2 is
  closed. A new signed field, optional or not, needs a new envelope
  `schema_version`, so that every older client refuses the manifest as a
  format it does not know rather than half reading it.
- A client that refuses one manifest keeps the rest of the catalog: the entry
  is listed without delivery (see the Refresh rules above and the local
  catalog read). A release may also keep new-format manifests out of the
  catalogs older clients read, by its release range and by publishing one
  catalog per release line; that is in addition to the schema change, not
  instead of it.
- The same holds for schema 1 (base and backend packs) and for the catalog
  body, which are exact as well.

There is no `backend`, `arrayfire`, `runtime_set_id` or device compatibility
object; any of them fails closed. A schema-1 manifest cannot declare
`plugin_pack`, and a schema-2 manifest cannot declare any other kind. A reader
that knows only schema 1 rejects a plugin manifest, and the catalog stays
browsable with delivery disabled for that entry, as for any invalid manifest.

Compatibility is the signed support status, platform, architecture, release
range and companion base. A `supported` plugin pack is activated after
extraction and integrity checks; it never takes a route verification.

Plugin packs install under `runtime/plugins/<plugin-id>/<pack-id>/`. Their
local state is `active-plugins.json`, a separate document so that plugin
activation never changes `active-runtime.json`, its generation, the ArrayFire
DLL checks, the loader paths or the route evidence tied to that identity:

```json
{
  "schema_version": 1,
  "base_pack_id": "<base-pack-id>",
  "plugins": [{"plugin_id": "<plugin-id>", "pack_id": "<pack-id>"}]
}
```

At most one pack is active per plugin ID. It is published atomically under the
same runtime mutation lease. Plugins whose companion base differs from the
active base are inactive. The Engine loads each active plugin pack folder as an
exact plugin folder; it does not scan `plugins/` for other versions, and it
refuses any other folder under `plugins/`.

Before it loads one, the Engine reads the pack's signed installed metadata
(`installed-metadata/<pack-id>.json`, verified with `trust/trusted-keys.json`
as Repair reads it, for exactly that plugin and pack id) and checks the folder
with the same file check Repair uses (`backend_pack_installed_files.h`): the
exact file set, then every component's size and SHA-256. It copies the
libraries into its per-user cache, opens each copy without write or delete
sharing, hashes it against its component and keeps it open until the library is
loaded; a copy that differs is copied once more, a second difference refuses
the load. A refused pack is not loaded and is reported with its reason; the
add-on cards show it as Damaged, and Repair replaces the folder. The check
proves integrity against the installed trust file; it does not protect against
a same-user change of that file.

The pack's `LICENSE` is the plugin's own licence, the one its `plugin.json`
declares in `license`: packaging takes `LICENSE` (or `LICENSE.txt`) from the
plugin folder and signs it as the `plugin-license` component. A plugin folder
without one fails packaging; the Engine's licence is never shipped in its
place, since it is not the licence of the plugin. The MuJoCo simulation plugin
is under the Apache License 2.0 (`plugins/simulation/mujoco/LICENSE`).

Packaging names every third-party notice (`--third-party-license NAME=PATH`,
PATH inside the plugin folder); a pack whose plugin ships third-party runtime
libraries without one fails. A library beside the plugin is left to the base
only when the base build output (`--build-dir`) has it and it is a vcpkg runtime
library of that build (`<triplet>/bin` of `--vcpkg-installed-dir`, by default
`build/vcpkg_installed`): fmt, spdlog, glfw3, brotli and OpenSSL for MuJoCo. A
library the plugin brings itself (`mujoco.dll`) always ships in the pack, even
when a plugin test target copied it into the build output. The MuJoCo
simulation pack, from a clean Release build of the plugin:

```
python redist/scripts/package_release.py plugin --plugin-dir plugins/simulation/mujoco \
  --base-pack-id <base-pack-id> \
  --third-party-license MuJoCo=bin/MUJOCO_LICENSE.txt \
  --third-party-license MuJoCo-third-party=bin/MUJOCO_THIRD_PARTY_NOTICES.txt \
  --third-party-license Gymnasium=assets/GYMNASIUM_LICENSE.txt
```

The Gymnasium notice covers the task models in `assets/` (MIT).

### Programs in a plugin pack

A plugin may bring programs the Engine starts for it: `plugin.json` lists each
in `programs` with an `id`, a `name` and an `entry` per system (`windows`,
`linux`, `macos`), a file under `programs/<id>/`. Packaging stages the whole
`programs/<id>/` folder of every program with an entry for the pack's system
and no other; a list the Engine would refuse, a missing entry or a link inside
the folder fails packaging. These files are ordinary signed components with
the source `plugin-program`: they are hashed with the rest of the add-on at
each Engine start. `executable` is true for a declared entry whatever its
suffix.

A program runs in a process of its own, so it ships every library it needs,
including one the base provides. When it brings any file besides its entry,
packaging requires a third-party notice.

A program must not write in the pack folder: a changed or added file makes the
add-on Damaged. The Engine starts it in a data folder outside the runtime. A
large program belongs in a plugin pack of its own, so that the plugin that
uses it stays small and the user chooses to install it.

## Customer Verification Summary

The consolidated installer reads the shared machine-local qualification
snapshot; it does not run a second probe registry. It presents route outcomes
from typed status and count fields and never renders internal matrix IDs,
evidence IDs, benchmark IDs, ticket names, or raw probe messages as customer
text. Crashes, timeouts, failed operations, unavailable operations, stale
evidence, and incomplete evidence remain distinct results with bounded next
actions.

A route may be labeled `Best measured` only when at least two active routes
passed the complete operation contract and contain finite positive samples
from the same fixed CyxWiz performance benchmark. One measured route is shown
as evidence without a comparative claim. Failed, inactive, unmatched, stale,
or differently benchmarked routes are never performance recommendations.

## Repair and Removal

Versioned pack directories are immutable while active. Repair first verifies
and stages the complete signed payload, deactivates the affected route,
rewrites any rollback reference to a complete retained runtime, quarantines
the corrupt directory, publishes the repaired directory, and only then may
reactivate it. It never overwrites an active directory in place.

The Engine queues Repair against the exact active backend and pack identity.
After that Engine process exits, the minimal bootstrapper validates the queued
identity and launches the platform's `cyxwiz-backend-pack-installer` executable.
The helper reuses
the signed catalog, manifest, extraction, lifecycle, and qualification
contracts. Qualification runs in the isolated route-probe child process; the
helper activates the repaired pack only when that exact candidate passes.
Failure leaves the complete pack inactive and retains the queued request for a
later retry.

A plugin pack is repaired from the CyxWiz Installer: a ticked Damaged add-on
runs the helper with `--plugin-pack-id <pack-id> --repair`, which re-delivers
the same signed pack, quarantines the damaged folder and publishes the
verified one. Like every change of an installation, it needs the installation's
Engine closed (the helper refuses with "CyxWiz is in use" while the Engine holds
the runtime); the repaired add-on loads at the next start.

Removal accepts optional backend packs only. It holds the shared runtime
mutation lease, deactivates an exact active pack, removes any rollback
reference to that pack, and atomically moves the directory into a private
per-pack quarantine before deletion. A process interruption may leave only an
inactive quarantine; repeating removal validates active and rollback state
before finishing that cleanup. The CPU base, active packs, rollback-protected
packs, links, and paths resolving outside the runtime root are never deleted.

## Trust and Rotation Policy

- Production pack and catalog signatures use Ed25519 detached signatures.
- Private keys remain outside source, build trees, packages, and application
  installations.
- The application ships a small versioned public-key trust root.
- A catalog may reference only an already trusted signing key.
- Key rotation overlaps old and new public keys for one release window; the
  new key is trusted before it becomes the sole signer.
- Pack revocation is distributed in a catalog signed by a still-trusted
  catalog key. Signing-key revocation is delivered only through a trusted
  application update that replaces the app-bundled trust root.
- Offline media includes the current app-bundled trust root and signed catalog
  needed to evaluate key/pack revocation and expiry at publication time.
- Downgrades require explicit policy and cannot select a revoked pack, key,
  runtime set, or unsupported CyxWiz release.
- Clock or expiry uncertainty fails closed for connected updates and requires
  an explicit offline-administrator workflow.

## Redistribution Policy

Every component records its source and has a corresponding packaged notice.
Release engineering must review redistribution rights for the exact versions
being shipped. The base may include CyxWiz, Python 3.12, ArrayFire unified/CPU,
MKL/TBB, and required VC++ application runtimes. Optional packs may include
legally redistributable ArrayFire plugins and their user-mode runtime closure.
Plugin packs may include the plugin, its reviewed third-party runtime (for
example MuJoCo, Apache-2.0) and that runtime's notices, but not libraries the
base already provides.
Hardware-vendor display, kernel, or compute drivers are never bundled.

Missing or incomplete notices fail packaging. A new runtime component cannot
be accepted by adding an undocumented wildcard; its source, closure, notice,
and compatibility requirements must be reviewed and represented explicitly.

## Validation Ownership

`backend_pack_contract.py` validates schema shape and semantic invariants
without executing package code. Native services own archive extraction,
signature verification, transaction staging, rollback, repair, and removal.
Runtime probing remains owned by Ticket 91. All consumers must use these
contracts rather than widen them inside GUI code.
