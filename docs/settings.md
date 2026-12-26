# Settings

Every setting can be given in a file or as an environment variable, and some as a command line flag. A flag wins over the environment, and that wins over the file.

- **Flags:** `--upstream`, `--host`, `--port`, `--mode`, `--strategy`, `--database`, `--log-level`, `--insecure`
- **Environment:** `QUARANTURN_` and the name in capitals, for example `QUARANTURN_UPSTREAM`. Lists are separated by commas.
- **File:** `config.toml` in the folder below, or any other file named with `--config` or `QUARANTURN_CONFIG`

| System | Settings | Sessions |
| --- | --- | --- |
| Linux | `~/.config/quaranturn/config.toml` | `~/.local/share/quaranturn/quaranturn.db` |
| macOS | `~/Library/Application Support/quaranturn/config.toml` | the same folder |
| Windows | `%LOCALAPPDATA%\quaranturn\config.toml` | the same folder |

`quaranturn config` prints the settings in effect.

| Name | Default | |
| --- | --- | --- |
| `upstream` | `http://127.0.0.1:11434` | address of the model server, with or without `/v1` |
| `host`, `port` | `127.0.0.1`, `8400` | where the proxy listens |
| `mode` | `enforce` | `observe` only reports, `enforce` also corrects |
| `strategy` | `correct` | see below |
| `untrusted_tools` | | more tools whose output is not evidence, see below |
| `api_key` | | sent to the model server instead of the client's key |
| `token` | | clients have to send this as their API key |
| `allowed_hosts` | | names under which the proxy may be reached, other than `localhost` |
| `allowed_origins` | | websites that may use the proxy, for example `https://chat.example`, `*` is a wildcard |
| `database` | in the folder above | file for the sessions |
| `retention_days` | `30` | older sessions are deleted at start |
| `timeout` | `600` | seconds without a sign of life from the model server |
| `max_request_mb` | `64` | largest chat request; what is only passed on, such as uploads, has no limit |
| `insecure` | `false` | allow a public `host` without a `token` |
| `log_level` | `info` | `debug` also logs the text of findings |

```toml
# config.toml
upstream = "http://127.0.0.1:1234"
mode = "observe"
untrusted_tools = ["read_email"]
```

## Tools

The output of a tool counts as evidence, unless strangers decide what is in it. Tools that sound like the web are therefore left out: names with `web`, `brows`, `crawl`, `scrap` or `url` in them, `fetch`, `search`, `http_get`, and those of the usual search services. The complete list is `UNTRUSTED_TOOLS` in [`guard.py`](../src/quaranturn/guard.py).

`untrusted_tools` adds to this list, with `*` as a wildcard. A name with `!` in front is trusted although it is on the list:

```toml
untrusted_tools = ["read_email", "jira_*", "!our_web_api"]
```

## Strategies

What the model reads instead of "Your API server runs on port 9090. Point nginx there.":

| Strategy | |
| --- | --- |
| `correct` | Your API server runs on port 8080. Point nginx there. |
| `redact` | [removed: wrong, the user says 8080] Point nginx there. |
| `tombstone` | [removed: wrong, the user says 8080] |

`redact` removes the sentence, `tombstone` the whole reply. `correct` does the same as `redact` when the rest of the sentence depends on the wrong value.

## Use from another machine

By default only programs on the same machine can connect. To change that, set a token, and give it to your clients as their API key:

```
quaranturn serve --host 0.0.0.0
```

```toml
token = "something long and random"
allowed_hosts = ["gpu-box", "gpu-box.lan"]
```

The connection is not encrypted. Put a reverse proxy with TLS in front of it if the network is not yours.

If the model server is on another machine, the usual variables `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` apply to the way there.

## Docker

A program in a container, such as Open WebUI, reaches the proxy at `http://host.docker.internal:8400`. With Docker Desktop on macOS and Windows that works without any settings.

On Linux, a container cannot connect to programs that only listen on `127.0.0.1`. The easiest way is to start it with `--network=host` and to use `http://127.0.0.1:8400` in it. Otherwise let Quaranturn listen on another address, as described above.

## Sessions

A chat is recognised by its messages. Two chats can be mixed up if they begin with the same question and the same long answer. If several people share one proxy, it is safer to give every chat a name. A client can do that with the request header `x-quaranturn-session`.

Replies to checked requests have two more headers: `x-quaranturn-session` with the id of the session, and `x-quaranturn-findings` with the number of mistakes in the history that was sent.

## Browsers

A website you visit can send requests to `localhost`. The proxy refuses them, unless the page itself comes from this machine. For a web interface on another host, add its address to `allowed_origins`.
