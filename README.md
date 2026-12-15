# Sales Cloud RAG

Retrieval-augmented search over this Salesforce repo (Apex, triggers, LWC/Aura, object & field metadata,
flows, docs), backed by **pgvector in Kubernetes**. A **Kubernetes Job** indexes the repo on every merge to the default
branch, and the **LiteLLM proxy** produces the embeddings (and, optionally, the `/ask` answers).

```
merge to main ──► GitLab CI ──► build image (only if rag/ changed)
                              ├─► kubectl apply -k   (pgvector StatefulSet, API, nightly CronJob)
                              └─► create Job sfrag-embed-<pipeline>-<job>
                                    init: git fetch <commit> (deploy token)
                                    main: chunk → LiteLLM /embeddings → upsert into pgvector (incremental)

Devin / clients ──► sfrag-api (/mcp, /search) ──► LiteLLM /embeddings (query) ──► pgvector HNSW search ──► [LiteLLM chat] ──► answer + sources
```

## Layout

| Path | What it is |
|---|---|
| `sfrag/chunking.py` | SFDX-aware chunking: Apex split on member boundaries (with class context on every chunk), metadata XML flattened to `key: value`, Markdown by heading, sliding window for the rest |
| `sfrag/embeddings.py` | `litellm` (default; batching, retries on 429/5xx with `Retry-After`, dimension checks), `local` (optional in-process sentence-transformers), `fake` (tests) |
| `sfrag/db.py` | Schema, upserts, filtered vector search |
| `sfrag/ingest.py` | The Job entrypoint: `python -m sfrag.ingest` |
| `sfrag/api.py` | `/search`, `/ask`, `/stats`, `/healthz`, and the MCP endpoint `/mcp`; bearer-token auth |
| `sfrag/mcp_server.py` | MCP tools for Devin and other agents: `search_salesforce_code`, `list_salesforce_metadata` |
| `devin/` | Devin MCP config to copy into the repo's `.devin/` folder |
| `k8s/optional/ingress.yaml` | Exposes the API/MCP endpoint outside the cluster |
| `k8s/base/` | Namespace, ConfigMaps, pgvector StatefulSet + NetworkPolicy, API Deployment, nightly CronJob |
| `k8s/jobs/embed-job.yaml` | Job template CI fills in per run |
| `scripts/mirror-images.sh` | Mirrors required third-party images (`pgvector`, `python`, `k8s`, `docker`) into Artifactory |
| `ci/rag.gitlab-ci.yml` | test → build → deploy → index |

## How indexing works

- **Incremental.** Each file's SHA-256 (plus model and chunk settings) is stored in `sfrag_files`. Unchanged files
  are skipped, changed files have their chunks replaced in one transaction, and deleted files are removed.
  A typical merge re-embeds a handful of files in seconds.
- **Safe.** A Postgres advisory lock stops two Jobs writing at once (CI also uses a `resource_group`).
  If the configured model or dimension doesn't match what the index was built with, the Job refuses to run
  until you trigger `rag:reindex`. That way you never end up with mixed vector spaces.
- **Scoped.** Defaults include Apex, triggers, LWC/Aura, objects/fields/validation rules/record types, flows,
  custom metadata, permission sets, named credentials and Markdown. Profiles, translations and static resources
  are excluded because they're noisy. Override with `INCLUDE_GLOBS` / `EXCLUDE_GLOBS` (comma-separated).
- **Metadata on every chunk**: `kind` (`apex_class`, `apex_trigger`, `lwc`, `field`, `object`, `flow`, `doc`, …),
  `api_name`, `sobject`, `component`, `is_test`. You can use it to filter searches.

## Setup (once)

1. **Copy `rag/` to the repo root** and include the CI file from your root `.gitlab-ci.yml`:
   ```yaml
   stages: [test, build, deploy, index]   # merge with your existing stages
   include:
     - local: rag/ci/rag.gitlab-ci.yml
   ```
2. **Artifactory registry.** All CI jobs and Kubernetes pods pull exclusively from your Artifactory namespace.
   - Set `ARTIFACTORY_REGISTRY` (e.g. `artifactory.example.com`), `ARTIFACTORY_NAMESPACE` (e.g. `docker-local/sfrag`), and `UPSTREAM_REGISTRY` (e.g. `${ARTIFACTORY_REGISTRY}/dockerhub-remote`) in `ci/rag.gitlab-ci.yml` or CI/CD variables.
   - Add masked CI/CD variables `ARTIFACTORY_USER`, `ARTIFACTORY_PASSWORD`, and `DOCKER_AUTH_CONFIG` (so GitLab Runner can pull job and service images from Artifactory).
   - Seed your Artifactory namespace once from a machine/runner with access to your upstream/remote Docker Hub proxy:
     ```bash
     ARTIFACTORY_REGISTRY=artifactory.example.com \
     ARTIFACTORY_NAMESPACE=docker-local/sfrag \
     UPSTREAM_REGISTRY=artifactory.example.com/dockerhub-remote \
     ARTIFACTORY_USER=... ARTIFACTORY_PASSWORD=... \
       sh rag/scripts/mirror-images.sh
     ```
     When bumping image tags later, run the manual **`rag:mirror-images`** CI job.
3. **Cluster access.** Install the [GitLab agent for Kubernetes](https://docs.gitlab.com/ee/user/clusters/agent/)
   and authorize it for this project. Set the CI/CD variable `KUBE_CONTEXT` to `<agent-project-path>:<agent-name>`.
   Set `KUBECTL_TAG` to the `alpine/k8s` tag that matches your cluster's minor version (default `1.36.7`).
4. **Edit `k8s/base/config.yaml`.** Set `GITLAB_REPO_URL`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` and `EMBEDDING_DIM`
   (see [LiteLLM](#litellm) below), plus `storageClassName` in `pgvector.yaml` if needed.
5. **Create secrets** (see `k8s/secrets.example.yaml`):
   - `sfrag-db`: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `SFRAG_READER_PASSWORD`
   - `sfrag-gitlab`: a project deploy token with `read_repository`
   - `sfrag-api`: `API_TOKENS`, the bearer token(s) clients and Devin use (comma-separated)
   - `sfrag-llm`: `EMBEDDING_API_KEY` (required) and `LLM_API_KEY` (only for `/ask`), both LiteLLM virtual keys
   - `sfrag-artifactory`: `docker-registry` image pull secret for `ARTIFACTORY_REGISTRY` (referenced by all pods)
6. Merge to main. The first pipeline builds and pushes `sfrag` to Artifactory, deploys pgvector and the API from Artifactory, and runs the first full index.

The API connects as `sfrag_reader`, which is created by the init script and is SELECT-only. Only the Job's role can write.
The init script runs **only on first start with an empty volume**. If you're pointing at an existing database,
run the SQL in `k8s/base/config.yaml` by hand.

## Querying

```bash
kubectl -n sfrag port-forward svc/sfrag-api 8080:80

# retrieval only
export TOKEN=...   # one of API_TOKENS
curl -s localhost:8080/search -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' -d '{
  "query": "where do we calculate broker commission on closed-won opportunities?",
  "k": 6, "kinds": ["apex_class", "apex_trigger", "flow"]
}' | jq '.results[] | {source_path, score}'

# retrieval + generation (needs LLM_MODEL set to a chat model alias on the proxy)
curl -s localhost:8080/ask -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"query": "which fields on Broker__c drive the commission rate?"}' | jq
```

`/ask` calls `/chat/completions` on the LiteLLM proxy. Retrieved Apex and metadata go into the prompt, so use a model
alias whose upstream provider is approved for source code. The same applies to the embedding model: every indexed
chunk is sent to it.

`/search` body: `query`, `k` (1–50), `kinds`, `path_prefix`, and `include_tests` (default false, so test classes are hidden).

## Using it from Devin

The API serves an **MCP server at `/mcp`** (Streamable HTTP, stateless, so any replica can answer). Devin Desktop,
Devin CLI and the Devin cloud agent all connect to remote MCP servers this way. Devin calls the tools when it needs
context, and its own model does the reasoning, so `/ask` and `LLM_MODEL` aren't needed for Devin.

| Tool | What Devin gets |
|---|---|
| `search_salesforce_code(query, k, kinds, path_prefix, include_tests)` | The top matching chunks with path, score and kind, in fenced code blocks. Every response starts with the commit the index was built from. |
| `list_salesforce_metadata(kind, sobject, name_contains, limit)` | An exact listing, not a semantic one, e.g. every field on `Broker__c` with type, label and description. |

Both tools are marked read-only. The server's instructions tell Devin to search before changing Apex, triggers,
flows or fields, and that its local working copy wins over the index for files it's editing.

**1. Make the endpoint reachable.** Apply `k8s/optional/ingress.yaml` after setting the host, ingress class and TLS.
- *Devin Desktop / CLI* runs on developer machines, so an internal hostname reachable over VPN is enough.
- *Devin cloud agent* sessions run on Cognition's infrastructure, so they need a URL reachable from there. That
  means either a public endpoint (TLS, bearer token, and ideally an IP allowlist) or your Devin enterprise/VPC
  networking. Every tool response contains repo source, so make this call with your security team.

**2. Create a token.** Add a value to `API_TOKENS` in the `sfrag-api` secret and restart the API
(`kubectl -n sfrag rollout restart deploy/sfrag-api`). Separate tokens for Desktop users and the cloud agent let
you revoke one without the other.

**3a. Devin Desktop / Devin CLI.** Commit `devin/mcp_config.json` to the repo as **`.devin/mcp_config.json`**, so everyone
who opens the repo gets the server. It reads the token from `SFRAG_MCP_TOKEN` in each developer's environment:

```json
{ "mcpServers": { "salescloud-rag": {
    "url": "https://sfrag.example.internal/mcp", "transport": "http",
    "headers": { "Authorization": "Bearer ${env:SFRAG_MCP_TOKEN}" } } } }
```

If env interpolation in `headers` doesn't work in your Devin version, put the literal token in
`.devin/mcp_config.local.json` instead (see `devin/mcp_config.local.example.json`). Devin keeps that file out of git.
Check the connection with `devin mcp list`, or the MCP panel in Devin Desktop.

**3b. Devin cloud agent.** An org admin adds it under **Customize > MCPs > + > New MCP** (or Add custom MCP for the whole
organization). Choose transport **HTTP**, URL `https://<host>/mcp`, and header `Authorization: Bearer <token>`, then use
**Test tools**. The two tools should be listed.

**Checking it by hand:**

```bash
curl -s https://<host>/mcp -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | jq '.result.tools[].name'
```

**Prompting tip.** Devin usually picks the tools up from their descriptions. For bigger tasks, saying
"use salescloud-rag to find existing implementations first" in the task makes it more reliable.

## LiteLLM

The Job and the API both call `POST {EMBEDDING_BASE_URL}/embeddings` with `EMBEDDING_MODEL`, which is the
**`model_name` alias from the proxy's `config.yaml`**, not the upstream model id. For example, with this proxy config:

```yaml
model_list:
  - model_name: sfrag-embed
    litellm_params:
      model: azure/text-embedding-3-small
      api_base: os.environ/AZURE_API_BASE
      api_key: os.environ/AZURE_API_KEY
```

set `EMBEDDING_MODEL=sfrag-embed` and `EMBEDDING_DIM=1536`. Check the dimension against the proxy before the first run:

```bash
curl -s $LITELLM/embeddings -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"sfrag-embed","input":["hello"]}' | jq '.data[0].embedding | length'
```

| Setting | Notes |
|---|---|
| `EMBEDDING_DIM` | Must equal the model's output. pgvector HNSW supports at most **2000** dims, so for `text-embedding-3-large` (3072) set `EMBEDDING_DIM=1536` and `EMBEDDING_SEND_DIMENSIONS=true`. |
| `EMBEDDING_SEND_DIMENSIONS` | Sends `dimensions` in the request. Only `text-embedding-3-*` style models accept it. |
| `EMBEDDING_EXTRA_PARAMS` | JSON merged into each request. The default tags spend as `sfrag` in LiteLLM. Cohere on Bedrock needs `{"input_type":"search_document"}`. |
| `EMBEDDING_QUERY_EXTRA_PARAMS` | JSON merged on top of `EMBEDDING_EXTRA_PARAMS` for search queries only, e.g. `{"input_type":"search_query"}` for Cohere. |
| `EMBEDDING_QUERY_PREFIX` | Leave empty for OpenAI/Azure/Titan/Cohere models. Set it only for instruction-tuned models such as bge or e5. |
| `EMBEDDING_BATCH_SIZE` | Inputs per request (default 64). Lower it if the proxy or upstream complains about request size. |
| `EMBEDDING_MAX_RETRIES` | Retries on 408/409/429/5xx and connection errors with jittered backoff, honouring `Retry-After`. |

**Keys and budget.** Create a virtual key scoped to the embedding model, with a budget, and put it in `sfrag-llm`
(the example in `k8s/secrets.example.yaml` shows the `/key/generate` call). The first full index is the only large
spend. After that, each merge embeds only the changed files, and each search embeds one short query.

**Network.** The pods reach the proxy over its in-cluster Service. If the LiteLLM namespace has ingress
NetworkPolicies, allow traffic from namespace `sfrag`.

**Changing models.** If you point `EMBEDDING_MODEL` at a different upstream model, or change `EMBEDDING_DIM`, run the
manual **`rag:reindex`** CI job. The Job refuses to mix vectors from two models until you do. Swapping the upstream
provider *behind the same alias* isn't detected, so treat that as a model change and reindex too.

**Embedding in-process instead.** Build with `--build-arg INCLUDE_LOCAL_MODEL=true --build-arg
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, then set `EMBEDDING_PROVIDER=local`, `EMBEDDING_DIM=384`, and the Job's resources
back to about 2 CPU / 4 Gi. This adds torch and the model to the image (~1 GB).

## Running locally

```bash
cd rag
pip install -r requirements-test.txt
pytest                                        # unit tests; DB tests skip without PGHOST
docker run -d --name pgv -e POSTGRES_PASSWORD=pw -p 5432:5432 pgvector/pgvector:0.8.7-pg16
PGHOST=localhost PGUSER=postgres PGPASSWORD=pw PGDATABASE=postgres pytest   # full suite

# index your checkout through LiteLLM
pip install -r requirements.txt
export EMBEDDING_BASE_URL=https://litellm.example.com EMBEDDING_API_KEY=sk-... EMBEDDING_MODEL=sfrag-embed EMBEDDING_DIM=1536
REPO_DIR=.. PGHOST=localhost PGUSER=postgres PGPASSWORD=pw PGDATABASE=postgres python -m sfrag.ingest
ALLOW_UNAUTHENTICATED=true PGHOST=localhost PGUSER=postgres PGPASSWORD=pw PGDATABASE=postgres uvicorn sfrag.api:app --port 8080
```

## Operations notes

- **Sizing.** A large Sales Cloud repo is usually tens of thousands of chunks, which is small for pgvector. The 20 Gi PVC
  and 2 Gi memory limit leave a lot of headroom. The Job pod is light (it only chunks and writes), so how long the first
  full index takes depends mostly on your proxy's rate limits. Later runs take seconds.
- **Backups and HA.** The StatefulSet is a single instance with no backups. The index can be rebuilt from git with `rag:reindex`,
  so that's often acceptable. If the API becomes something people rely on, move the database to an operator such as
  CloudNativePG (it supports the `pgvector` image) for replicas and scheduled backups.
- **Filtered search.** Filtered queries use pgvector 0.8's `hnsw.iterative_scan`, so filters like `kinds: ["field"]` still return
  `k` results. Keep the image at 0.8 or later.
- **Nightly CronJob.** `sfrag-embed-nightly` re-syncs against `main` in case a pipeline was skipped. Delete it from
  `k8s/base/kustomization.yaml` if you don't want it.
- **Probes.** `/livez` (liveness) doesn't touch Postgres, so a database blip doesn't restart the API. `/healthz` (readiness)
  does check it. Before the first ingest, `/search` returns 503 and the MCP tools return a "not built yet" message instead
  of erroring. `rag:reindex` builds into staging tables and swaps them atomically, so queries keep serving during a rebuild.
- **Chunker changes.** If you change chunking code, bump `CHUNKER_VERSION` in `sfrag/chunking.py`. The next run
  re-chunks every file without a full `REINDEX`.
